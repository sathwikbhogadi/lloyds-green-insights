import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
const targets=await(await fetch('http://127.0.0.1:9225/json/list')).json();
const target=targets.find(t=>t.type==='page');
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
let id=0;const pending=new Map();const errors=[];
ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result)}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text)};
const send=(method,params={})=>new Promise((resolve,reject)=>{const key=++id;const timer=setTimeout(()=>reject(Error('CDP timeout: '+method)),20000);pending.set(key,{resolve,reject,timer});ws.send(JSON.stringify({id:key,method,params}))});
const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.text);return r.result.value};
const wait=async expression=>{for(let i=0;i<150;i++){if(await evaluate(expression))return;await new Promise(r=>setTimeout(r,400))}throw Error('Timed out: '+expression)};
const choose=async(selector,value)=>{await evaluate(`(()=>{const el=document.querySelector(${JSON.stringify(selector)});el.value=${JSON.stringify(value)};el.dispatchEvent(new Event('change',{bubbles:true}));})()`)};
const screenshot=async name=>{await evaluate('window.scrollTo(0,0)');const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await writeFile('.checks/'+name,Buffer.from(data,'base64'))};
try{
 await mkdir('.checks',{recursive:true});
 await send('Runtime.enable');await send('Page.enable');
 await send('Emulation.setDeviceMetricsOverride',{width:1500,height:1100,deviceScaleFactor:1,mobile:false});
 await send('Page.navigate',{url:'http://127.0.0.1:5173/business'});
 await wait("document.querySelectorAll('.landscape-row').length===6 && document.querySelectorAll('.shortlist-table tbody tr').length>0");
 for(const selector of ['[aria-label="Shortlist scheme"]','#segment-product'])assert.equal(await evaluate(`document.querySelector(${JSON.stringify(selector)}).options.length`),6);
 assert.ok(await evaluate("document.querySelector('.brand-horse').naturalWidth>0"));
 assert.equal(await evaluate("!!document.querySelector('.workspace-switch')"),false);
 await wait("document.querySelectorAll('.optional-summary-grid>div').length===2");
 await screenshot('business-redesign-desktop.png');
 for(const scheme of ['GP05','GP06']){
  await choose('[aria-label="Shortlist scheme"]',scheme);
  await wait(`document.querySelector('.shortlist-summary strong')?.textContent===${JSON.stringify(scheme==='GP05'?'Green Investments':'Green Loans')} && !document.querySelector('.segments-card [role="status"]')`);
  assert.equal(await evaluate('document.querySelectorAll(".error-box").length'),0);
  assert.ok(await evaluate('document.querySelectorAll(".shortlist-table tbody tr").length>0'));
  if(scheme==='GP05'){
   assert.ok(await evaluate("document.querySelector('[aria-label=\"Shortlist ranking\"] option[value=impact]').disabled"));
   assert.ok(await evaluate("document.querySelector('.segments-card').textContent.includes('Not estimated')"));
  }else{
   await choose('[aria-label="Shortlist ranking"]','impact');
   await wait("document.querySelectorAll('.shortlist-table tbody tr').length>0");
  }
  console.log(scheme+': shortlist and segments loaded');
 }
 await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
 await screenshot('business-redesign-mobile.png');
 assert.ok(await evaluate('document.documentElement.scrollWidth<=window.innerWidth'),'Business should fit mobile width');
 await send('Page.navigate',{url:'http://127.0.0.1:5173/customer?customer=C23268'});
 await wait("document.querySelectorAll('.personal-product').length===6");
 await screenshot('customer-redesign-mobile.png');
 assert.ok(await evaluate('document.documentElement.scrollWidth<=window.innerWidth'),'Customer should fit mobile width');
 for(const scheme of ['GP05','GP06']){
  await evaluate(`document.querySelector('[data-scheme=${scheme}]').click()`);
  assert.equal(await evaluate("document.querySelector('.personal-opportunity h2').textContent"),scheme==='GP05'?'Green Investments':'Green Loans');
 }
 await send('Emulation.setDeviceMetricsOverride',{width:1500,height:1100,deviceScaleFactor:1,mobile:false});
 await screenshot('customer-redesign-desktop.png');
 assert.equal(errors.length,0,errors.join('; '));
 console.log('Six landscape rows; six options in both dropdowns; supplied logo; desktop/mobile layouts and customer scheme selection verified.');
}finally{ws.close()}
