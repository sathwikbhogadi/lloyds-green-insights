import {BarChart3} from 'lucide-react';
import type {Profile} from './types';
import {num} from './data';
import {Card} from './ui';
export function SpendChart({profile}:{profile:Profile}) {
 const categories=[['spend_fuel_12m','Fuel'],['spend_automotive_12m','Car costs'],['spend_utilities_12m','Utilities'],['spend_public_transport_12m','Transport'],['spend_electricity_12m','Electricity'],['spend_gas_12m','Gas'],['spend_home_improvement_12m','Home improvements']];
 const recorded=categories.filter(([key])=>profile.spend_12m_gbp[key]!=null).sort((a,b)=>profile.spend_12m_gbp[b[0]]!-profile.spend_12m_gbp[a[0]]!);
 const missing=categories.filter(([key])=>profile.spend_12m_gbp[key]==null);
 const max=Math.max(1,...recorded.map(([key])=>profile.spend_12m_gbp[key]!));
 const ceiling=Math.ceil(max/1000)*1000;
 return <Card className="spend-card refined-spend"><div className="card-heading"><div><div className="eyebrow">YOUR EVERYDAY SPENDING</div><h2>Where your money goes</h2></div><BarChart3 size={19}/></div><div className="spend-highlight"><strong>{recorded.length?`GBP ${num(profile.spend_12m_gbp[recorded[0][0]])}`:'Unavailable'}</strong><span>{recorded.length?`${recorded[0][1]} - largest recorded category`:'No spending data available'}</span></div>{recorded.length>0&&<div className="spend-plot"><div className="spend-axis" aria-hidden="true">{[1,.5,0].map(t=><span key={t}>{num(ceiling*t)}</span>)}</div><div className="spend-columns" role="list" aria-label="Recorded spending by category">{recorded.map(([key,label],i)=>{const value=profile.spend_12m_gbp[key]!;return <div className="spend-column" role="listitem" key={key}><div className="spend-column-track"><div className={`spend-column-bar ${i===0?'leading':''}`} style={{height:`${value/ceiling*100}%`}}><span>{num(value)}</span></div></div><span className="spend-column-label">{label}</span></div>;})}</div></div>}{missing.length>0&&<div className="spend-missing"><span>Not recorded</span><p>{missing.map(([,label])=>label).join(' / ')}</p></div>}<div className="chart-caption">GBP / {num(profile.identity.months_observed)} months of history / Categories may overlap</div></Card>;
}
