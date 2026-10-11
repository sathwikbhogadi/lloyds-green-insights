import {ArrowDownRight, ArrowUpRight, CarFront, House, Leaf, ShieldCheck, Sun} from 'lucide-react';
import {num, products} from './data';
import type {Summary} from './types';

function GreenNeighbourhood() {
  return <div className="green-neighbourhood" aria-hidden="true">
    <div className="neighbourhood-sun"><Sun size={35}/></div>
    <div className="neighbourhood-orbit"/>
    <svg viewBox="0 0 360 230" className="neighbourhood-art" fill="none">
      <path d="M0 201C74 172 116 190 175 186C238 182 290 152 360 179V230H0Z" fill="#d6e8b9"/>
      <path d="M24 224C107 202 242 219 348 196" stroke="#a5c588" strokeWidth="2"/>
      <path d="M89 114L164 56L242 114V195H89Z" fill="#fffdf4" stroke="#224e39" strokeWidth="2"/>
      <path d="M73 117L164 45L257 117" stroke="#224e39" strokeWidth="8" strokeLinecap="round" strokeLinejoin="round"/>
      <path d="M137 195V139H174V195" fill="#236c46"/>
      <path d="M102 126H125V151H102ZM191 126H221V156H191Z" fill="#c8e8db" stroke="#224e39" strokeWidth="2"/>
      <path d="M169 73L214 108H158L125 108Z" fill="#1e4d3d" stroke="#fffdf4" strokeWidth="2"/>
      <path d="M160 81L194 108M146 93H195M176 77L158 108" stroke="#79b89c" strokeWidth="1.5"/>
      <path d="M41 190V129M306 188V112" stroke="#466d3c" strokeWidth="4"/>
      <ellipse cx="41" cy="122" rx="26" ry="37" fill="#79a86c"/>
      <ellipse cx="306" cy="108" rx="28" ry="44" fill="#236c46"/>
      <path d="M226 190H292V168L279 155H243L232 168H226Z" fill="#bdd988" stroke="#224e39" strokeWidth="2"/>
      <path d="M242 160H276L283 171H235Z" fill="#f7fff7"/>
      <circle cx="239" cy="190" r="8" fill="#224e39"/><circle cx="280" cy="190" r="8" fill="#224e39"/>
    </svg>
    <span className="scene-label scene-label-home"><House size={14}/>A better home</span>
    <span className="scene-label scene-label-travel"><CarFront size={14}/>A cleaner journey</span>
  </div>;
}

export function CustomerHero({options,schemes}:{options:number;schemes:number}) {
  return <section className="customer-welcome editorial-hero">
    <div className="hero-copy"><span className="hero-kicker"><span/>PERSONAL BANKING, GREENER THINKING</span>
      <h2>Good for your world.<br/><em>Better for tomorrow.</em></h2>
      <p>From the home you love to the journeys you take. Find thoughtful green options, made relevant to you.</p>
      <a className="hero-action" href="#green-options">Explore your green options<ArrowUpRight size={18}/></a>
      <div className="hero-proof"><span><strong>{schemes}</strong> schemes assessed</span><span><strong>{options}</strong> worth exploring</span><span><ShieldCheck size={16}/>Always your choice</span></div>
    </div><GreenNeighbourhood/>
  </section>;
}

export function PortfolioHero({summary,mode}:{summary:Summary;mode:'expected'|'max_potential'}) {
  const emission=summary.impact_totals_per_year.emissions_kg_co2e[mode];
  const rows=Object.entries(summary.products).map(([id,p])=>({id,value:p.impact.emissions_kg_co2e_per_year?.[mode]??0}));
  const maximum=Math.max(1,...rows.map(r=>r.value));
  return <section className="portfolio-hero">
    <div className="portfolio-hero-copy"><span className="hero-kicker"><span/>YOUR PORTFOLIO. POSITIVE POSSIBILITIES.</span>
      <h2>Turn insight<br/>into <em>greener impact.</em></h2>
      <p>A clearer view of your customers, the opportunities that fit, and the difference they could make.</p>
      <a href="#customer-shortlist" className="hero-action">Discover your next opportunity<ArrowUpRight size={18}/></a>
    </div>
    <div className="hero-impact-panel"><span className="hero-panel-label"><Leaf size={15}/>{mode==='expected'?'EXPECTED':'MAXIMUM POTENTIAL'} ANNUAL IMPACT</span>
      <div className="hero-impact-value">{num(emission/1000,1)}<span>t CO₂e</span><ArrowDownRight size={32}/></div>
      <p>Modelled avoided emissions · four core schemes</p>
      <div className="hero-product-bars">{rows.map(r=><div key={r.id}><span>{products[r.id].name}</span><div><i style={{width:`${Math.max(1,r.value/maximum*100)}%`}}/></div><strong>{num(r.value/1000,1)} t</strong></div>)}</div>
    </div>
  </section>;
}
