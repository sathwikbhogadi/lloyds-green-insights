import {useState} from 'react';
import {get} from './api';
import {num, optionalProducts} from './data';
import {useLoad} from './hooks';
import {Badge, Card, ProductIcon} from './ui';
import type {Status} from './types';

// Bank view of the optional products GP05/GP06: own endpoint, never mixed into the required GP01-GP04 totals.
interface OptionalImpact { expected: number | null; max_potential: number | null; customers_with_estimate: number; customers_without_estimate: number }
export interface OptionalSummary { products: Record<string, {status_counts: Partial<Record<Status, number>>; recommended: number; expected_take_ups: number; impact: {emissions_kg_co2e_per_year: OptionalImpact}}>; note: string }

export function BusinessOptional({refresh, split, mode}: {refresh: number; split: string; mode: 'expected' | 'max_potential'}) {
  const [attempt,setAttempt]=useState(0);
  const res = useLoad<OptionalSummary>(`optional:${refresh}:${split}:${attempt}`, s => get(`/business/optional${split ? `?split=${split}` : ''}`, s));
  const d = res.data;
  if (res.loading) return <Card className="optional-summary"><p role="status">Loading Green Investments and Green Loans...</p></Card>;
  if (res.error) return <Card className="optional-summary"><h2>Green Investments &amp; Green Loans</h2><p>These options are temporarily unavailable.</p><button className="outline" onClick={()=>setAttempt(n=>n+1)}>Retry options</button></Card>;
  if (!d) return null;
  return <Card className="optional-summary"><div className="card-heading"><div><div className="eyebrow">OPTIONAL PRODUCTS</div><h2>Other green options</h2></div><Badge>Reported separately</Badge></div>
    <div className="optional-summary-grid">{Object.entries(d.products).map(([id, p]) => {const e = p.impact.emissions_kg_co2e_per_year; return <div key={id}>
      <span><ProductIcon id={id}/> {optionalProducts[id]?.name ?? id}</span>
      <strong>{num(p.recommended)}<small>recommended · {num(p.expected_take_ups, 1)} expected take-ups · {num(p.status_counts.RULED_OUT ?? 0)} ruled out</small></strong>
      <small>{e[mode] === null ? 'Impact not estimated (depends on fund holdings)' : `${num(e[mode]! / 1000, 1)} t CO₂e / year ${mode === 'expected' ? 'expected' : 'maximum potential'} · ${num(e.customers_with_estimate)} of ${num(p.recommended)} customers have an estimate`}</small>
    </div>;})}</div>
    <p className="muted">{d.note} Interest is an estimate, not approval.</p></Card>;
}
