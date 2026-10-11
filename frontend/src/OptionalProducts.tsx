import type {ReactNode} from 'react';
import {ArrowRight, Check, HandCoins, Info, Leaf, Sprout} from 'lucide-react';
import {get} from './api';
import {canAct, num, reason} from './data';
import {useLoad} from './hooks';
import {Badge, Card} from './ui';
import {customerStatus} from './CustomerPage';
import type {Opportunity, Status} from './types';

// Optional products GP05/GP06: separate endpoints, never mixed into the required GP01-GP04 totals.
export const optionalProducts: Record<string, {name: string; benefit: string; icon: typeof Sprout}> = {
  GP05: {name: 'Green Investments', benefit: 'Grow your savings in sustainable funds', icon: Sprout},
  GP06: {name: 'Green Loans', benefit: 'Borrow for a green purpose', icon: HandCoins},
};
const notEstimated: Record<string, string> = {
  GP05: 'The impact of an investment depends on what the fund holds, so we don’t estimate a figure.',
  GP06: 'We can only estimate this when the loan would fund home energy upgrades.',
};

interface OptionalResponse { customer_id: string; opportunities: Opportunity[] }
interface OptionalImpact { expected: number | null; max_potential: number | null; customers_with_estimate: number; customers_without_estimate: number }
interface OptionalSummary { products: Record<string, {status_counts: Partial<Record<Status, number>>; recommended: number; expected_take_ups: number; impact: {emissions_kg_co2e_per_year: OptionalImpact}}>; note: string }

const Icon = ({id}: {id: string}) => {const I = optionalProducts[id]?.icon || Leaf; return <span className="product-icon"><I size={19}/></span>;};

export function CustomerOptional({customerId, open}: {customerId: string; open: (title: string, body: ReactNode) => void}) {
  const res = useLoad<OptionalResponse>(`optional:${customerId}`, s => get(`/customers/${encodeURIComponent(customerId)}/optional`, s));
  const opps = res.data?.opportunities ?? [];
  if (res.loading || res.error || !opps.length) return null;    // optional extra: hide quietly if unavailable
  const explore = (o: Opportunity) => open(optionalProducts[o.product_id].name, <div className="action-demo"><span className="large-icon"><Leaf size={28}/></span><h3>{o.action}</h3><p>You can use this preview to explore the option. No application or account change will be submitted.</p><p className="muted">Any investment or loan would be subject to the bank’s product criteria, suitability, affordability and approval process.</p></div>);
  return <>
    <div className="customer-section-heading"><div><h2>Other green options</h2><p>More ways to make your money greener.</p></div><Badge tone="outlined">{opps.filter(canAct).length} to explore</Badge></div>
    <div className="optional-grid">{opps.map(o => {
      const impact = o.impact.find(i => i.metric === 'emissions_kg_co2e');
      return <Card key={o.product_id} className="optional-card">
        <div className="card-heading"><div><h3>{optionalProducts[o.product_id]?.name ?? o.opportunity}</h3><p className="muted">{optionalProducts[o.product_id]?.benefit}</p></div><Icon id={o.product_id}/></div>
        <Badge tone={o.status === 'INSUFFICIENT_DATA' ? 'amber' : canAct(o) ? '' : 'neutral'}>{customerStatus(o)}</Badge>
        {o.status === 'RULED_OUT' && <p className="muted">{o.rule_out_codes.map(reason).join(' ')}</p>}
        {o.status === 'RECOMMENDED' && o.reason_codes.length > 0 && <div className="personal-reasons">{o.reason_codes.slice(0, 3).map(c => <div key={c}><span className="reason-check"><Check size={14}/></span><span>{reason(c)}</span></div>)}</div>}
        {o.status === 'RECOMMENDED' && <div className="optional-impact">{impact?.status === 'OK' && impact.value !== null
          ? <><strong>≈{num(impact.value)} kg CO₂e</strong> avoided each year (estimate)<p className="muted">{impact.assumptions[0]}</p></>
          : <><Info size={14}/><span>{notEstimated[o.product_id] ?? 'We need more information to estimate the impact.'}</span></>}</div>}
        {canAct(o) && <button className="primary" onClick={() => explore(o)}>{o.action}<ArrowRight size={17}/></button>}
      </Card>;
    })}</div>
  </>;
}

export function BusinessOptional({refresh, split, mode}: {refresh: number; split: string; mode: 'expected' | 'max_potential'}) {
  const res = useLoad<OptionalSummary>(`optional:${refresh}:${split}`, s => get(`/business/optional${split ? `?split=${split}` : ''}`, s));
  const d = res.data;
  if (res.loading || res.error || !d) return null;
  return <Card className="optional-summary"><div className="card-heading"><div><div className="eyebrow">OPTIONAL PRODUCTS</div><h2>Other green options</h2></div><Badge>Reported separately</Badge></div>
    <div className="optional-summary-grid">{Object.entries(d.products).map(([id, p]) => {const e = p.impact.emissions_kg_co2e_per_year; return <div key={id}>
      <span><Icon id={id}/> {optionalProducts[id]?.name ?? id}</span>
      <strong>{num(p.recommended)}<small>recommended · {num(p.expected_take_ups, 1)} expected take-ups · {num(p.status_counts.RULED_OUT ?? 0)} ruled out</small></strong>
      <small>{e[mode] === null ? 'Impact not estimated (depends on fund holdings)' : `${num(e[mode]! / 1000, 1)} t CO₂e / year ${mode === 'expected' ? 'expected' : 'maximum potential'} · ${num(e.customers_with_estimate)} of ${num(p.recommended)} customers have an estimate`}</small>
    </div>;})}</div>
    <p className="muted">{d.note} Interest is an estimate, not approval.</p></Card>;
}
