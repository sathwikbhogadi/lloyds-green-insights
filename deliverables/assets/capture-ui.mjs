import {writeFile} from 'node:fs/promises';
const targets=await(await fetch('http://127.0.0.1:9225/json/list')).json();
const ws=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
let id=0;const pending=new Map();
ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result)}};
const send=(method,params={})=>new Promise((resolve,reject)=>{const key=++id;pending.set(key,{resolve,reject});ws.send(JSON.stringify({id:key,method,params}))});
const evaluate=async expression=>(await send('Runtime.evaluate',{expression,returnByValue:true})).result.value;
const wait=async expression=>{for(let i=0;i<100;i++){if(await evaluate(expression))return;await new Promise(r=>setTimeout(r,350))}throw Error(expression)};
const capture=async(name,selector=null,maxHeight=1200)=>{await evaluate('window.scrollTo(0,0)');const clip=selector?await evaluate(`(()=>{const r=document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();return {x:r.x,y:r.y+window.scrollY,width:r.width,height:Math.min(r.height,${maxHeight}),scale:1}})()`):{x:0,y:0,width:1440,height:1000,scale:1};const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip});await writeFile('deliverables/assets/'+name,Buffer.from(data,'base64'))};
try{
 await send('Page.enable');await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
 await send('Page.navigate',{url:'http://127.0.0.1:5173/customer?customer=C23268'});
 await wait("document.querySelectorAll('.personal-product').length===6");
 await capture('customer-desktop.png');await capture('customer-options.png','.personal-products');await capture('customer-featured.png','.personal-grid',600);
 await send('Page.navigate',{url:'http://127.0.0.1:5173/business'});
 await wait("document.querySelectorAll('.landscape-row').length===6 && document.querySelectorAll('.shortlist-table tbody tr').length===10");
 await capture('business-desktop.png');await capture('business-landscape.png','.business-grid>.card:first-child',1100);await capture('business-shortlist.png','.customer-shortlist',485);
 console.log('Captured 6 current frontend images for the submission.');
}finally{ws.close()}
