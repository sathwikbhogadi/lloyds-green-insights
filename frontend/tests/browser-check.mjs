// No browser automation dependency. Uses a separately launched local Chrome CDP port.
// node tests/browser-check.mjs (Chrome: --headless=new --remote-debugging-port=9225 --user-data-dir=<isolated directory>)
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';

const targets=await(await fetch('http://127.0.0.1:9225/json/list')).json();
const target=targets.find(t=>t.type==='page');
if(!target)throw new Error('Launch the isolated Chrome browser on port 9225 first.');
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
let id=0;const pending=new Map();const errors=[];
ws.onmessage=event=>{const m=JSON.parse(event.data);if(m.id){const p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(new Error(m.error.message)):p.resolve(m.result);}}if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text);};
const send=(method,params={})=>new Promise((resolve,reject)=>{const next=++id;const timer=setTimeout(()=>{pending.delete(next);reject(new Error(`CDP timeout: ${method}`));},15000);pending.set(next,{resolve,reject,timer});ws.send(JSON.stringify({id:next,method,params}));});
const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.text);return r.result.value;};
const wait=async expression=>{const end=Date.now()+30000;while(Date.now()<end){if(await evaluate(expression))return;await new Promise(r=>setTimeout(r,200));}throw new Error(`Timed out: ${expression}`);};
const click=async text=>{assert.ok(await evaluate(`(()=>{const b=[...document.querySelectorAll('button')].find(e=>e.textContent.trim()===${JSON.stringify(text)});if(!b)return false;b.click();return true})()`),`Button: ${text}`);};
const customer=async value=>{await evaluate(`(()=>{const i=document.querySelector('#customer-search');Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(i,${JSON.stringify(value)});i.dispatchEvent(new Event('input',{bubbles:true}));})()`);await new Promise(r=>setTimeout(r,50));await evaluate(`document.querySelector('.search').requestSubmit()`);};
const screenshot=async file=>{const {data}=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await writeFile(`.checks/${file}`,Buffer.from(data,'base64'));};
try {
 await mkdir('.checks',{recursive:true});await send('Runtime.enable');await send('Page.enable');
 await send('Emulation.setDeviceMetricsOverride',{width:1600,height:1110,deviceScaleFactor:1,mobile:false});
 await send('Page.navigate',{url:'http://127.0.0.1:5173/customer'});
 await wait(`!!document.querySelector('.personal-opportunity')`);
 assert.equal(await evaluate(`!!document.querySelector('#customer-search')`),false);
 assert.equal(await evaluate(`document.body.innerText.includes('Stress tests')||document.body.innerText.includes('Business dashboard')||document.body.innerText.includes('Likelihood of interest')||document.body.innerText.includes('Confidence score')`),false);
 assert.ok(await evaluate(`document.querySelector('.impact-number').innerText.includes('4,929')`));
 await screenshot('customer-desktop.png');
 await click('Why this might suit me');await wait(`document.querySelector('dialog')?.open`);
 await evaluate(`document.querySelector('[aria-label="Close details"]').click()`);
 await evaluate(`document.querySelectorAll('.personal-product')[2].click()`);
 assert.equal(await evaluate(`!!document.querySelector('.personal-opportunity .primary')`),false);
 await click('My details');await wait(`!!document.querySelector('.profile-grid')`);
 assert.equal(await evaluate(`document.body.innerText.includes('Propensity')||document.body.innerText.includes('Model version')`),false);
 await click('My green overview');
 await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
 assert.equal(await evaluate(`document.documentElement.scrollWidth>innerWidth`),false);
 await screenshot('customer-mobile.png');
 await evaluate(`document.querySelector('[aria-label="Open navigation"]').click()`);await wait(`!!document.querySelector('.sidebar.open')`);await click('My details');await wait(`!!document.querySelector('.profile-grid')`);
 assert.equal(await evaluate(`!!document.querySelector('.sidebar.open')`),false);
 await send('Emulation.setDeviceMetricsOverride',{width:1600,height:1110,deviceScaleFactor:1,mobile:false});
 await send('Page.navigate',{url:'http://127.0.0.1:5173/business'});await wait(`!!document.querySelector('.landscape')`);
 assert.ok(await evaluate(`document.body.innerText.includes('20,000')`));
 assert.equal(await evaluate(`document.body.innerText.includes('Stress tests')||document.body.innerText.includes('My green overview')`),false);
 await screenshot('portfolio-desktop.png');
 await evaluate(`(()=>{const s=document.querySelector('.filters select');s.value='test';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);
 await wait(`document.querySelector('.metrics')?.innerText.includes('3,000')`);
 await customer('C23268');await wait(`!!document.querySelector('.profile-grid')`);
 assert.ok(await evaluate(`document.body.innerText.includes('30,000')`));
 await send('Page.navigate',{url:'http://127.0.0.1:5173/customer?customer=C10241'});await wait(`!!document.querySelector('.personal-products')`);
 await evaluate(`document.querySelectorAll('.personal-product')[0].click()`);
 assert.equal(await evaluate(`!!document.querySelector('.personal-opportunity .primary')`),false);
 assert.ok(await evaluate(`document.querySelector('.personal-opportunity').innerText.includes('We need to check a detail')`));
 await send('Page.navigate',{url:'http://127.0.0.1:5173/customer?customer=C999999'});await wait(`!!document.querySelector('.error-box')`);
 assert.equal(await evaluate(`!!document.querySelector('.impact-number')`),false);
 assert.deepEqual(errors,[],'No browser runtime errors');
 console.log('PASS: separate customer/bank entries, no stress tests or model scores in customer UI, shared profile facts, product selection, explanation dialog, review action suppression, portfolio filters, mobile navigation and error handling.');
} finally {ws.close();}
