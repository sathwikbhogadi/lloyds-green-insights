import type {ReactNode} from 'react';
import {ArrowUpRight, RefreshCw, Info, LoaderCircle, CarFront, Home, Sun, FileText, Sprout, HandCoins} from 'lucide-react';
import {productInfo,pct} from './data';
const icons={car:CarFront,home:Home,sun:Sun,paper:FileText,sprout:Sprout,coins:HandCoins};
export function Card({children,className=''}:{children:ReactNode;className?:string}) {return <section className={`card ${className}`}>{children}</section>;}
export function Badge({children,tone=''}:{children:ReactNode;tone?:string}) {return <span className={`badge ${tone}`}>{children}</span>;}
export function ErrorBox({message,retry}:{message:string;retry:()=>void}) {return <div className="error-box" role="alert"><Info size={21}/><div><strong>We couldn’t load this information</strong><p>{message}</p></div><button className="outline" onClick={retry}><RefreshCw size={15}/>Retry</button></div>;}
export function Loading() {return <div className="loading" role="status"><LoaderCircle className="spin" size={26}/><span>Bringing your insights together…</span><div className="skeleton-grid">{[1,2,3,4,5,6].map(i=><div key={i}/>)}</div></div>;}
export function ProductIcon({id}:{id:string}) {const Icon=icons[productInfo[id]?.icon||'paper'];return <span className="product-icon"><Icon size={19}/></span>;}
export function Metric({title,value,caption,green=false,onClick}:{title:string;value:ReactNode;caption:ReactNode;green?:boolean;onClick?:()=>void}) {return <Card className={`metric ${green?'metric-green':''}`}><div className="metric-top"><span>{title}</span>{onClick&&<button className="circle-button" aria-label={`View ${title.toLowerCase()}`} onClick={onClick}><ArrowUpRight size={18}/></button>}</div><div className="metric-number">{value}</div><div className="metric-caption">{caption}</div></Card>;}
export function Progress({label,value,confidence=false}:{label:string;value:number|null;confidence?:boolean}) {return <div className="progress-block"><div><span>{label}{confidence&&<span className="help-dot" title="A heuristic based on bootstrap model agreement and data completeness. It is not a probability of correctness or a statistical confidence interval."> ⓘ</span>}</span><strong>{confidence?value==null?'Unavailable':`${value.toFixed(2)} / 1`:pct(value)}</strong></div><meter min="0" max="1" value={value??0} aria-label={label} className={confidence?'light':''}/></div>;}

