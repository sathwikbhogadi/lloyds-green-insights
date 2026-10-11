import type { Opportunity } from './types';
type ProductInfo = {name:string;icon:'car'|'home'|'sun'|'paper'|'sprout'|'coins';headline:string};
export const products: Record<string,ProductInfo> = {
  GP01:{name:'EV Finance',icon:'car',headline:'An electric future could work for you'},
  GP02:{name:'Green Home Loan',icon:'home',headline:'A little less energy. A better home.'},
  GP03:{name:'Solar Finance',icon:'sun',headline:'Explore the potential of solar'},
  GP04:{name:'Paperless Banking',icon:'paper',headline:'A simpler way to bank'},
};
// Optional products: shown to customers alongside the four above, but kept out of `products` so bank-side
// pickers (shortlist, segments) only list GP01-GP04.
export const optionalProducts: Record<string,ProductInfo> = {
  GP05:{name:'Green Investments',icon:'sprout',headline:'Green investments could suit your savings goals'},
  GP06:{name:'Green Loans',icon:'coins',headline:'A green loan could help fund your next green project'},
};
export const productInfo: Record<string,ProductInfo> = {...products, ...optionalProducts};
export const reasons:Record<string,string> = {
  HIGH_FUEL_SPEND:"Your fuel spending is higher than most customers'.", HIGH_ANNUAL_MILEAGE:'You drive more miles than most customers each year.', EXISTING_VEHICLE:'You currently drive a petrol, diesel or hybrid vehicle.', EXISTING_VEHICLE_LOAN:'You already finance a vehicle with us.', OLDER_VEHICLE:'Your vehicle is 8 or more years old.', HOME_OWNER:'You own your home.', EXISTING_MORTGAGE:'You have a mortgage with us.', HIGH_ELECTRICITY_USE:"Your electricity use is higher than most homes'.", HIGH_GAS_USE:"Your gas use is higher than most homes'.", HIGH_ENERGY_SPEND:"Your energy bills are higher than most customers'.", HOME_IMPROVEMENT_ACTIVITY:'You have been spending on home improvements.', GOOD_SOLAR_REGION:'Your region gets above-average sunlight for solar panels.', PAPER_STATEMENTS:'You still receive paper statements.', HIGH_DIGITAL_ACTIVITY:'You use online and mobile banking a lot.', LOW_BRANCH_USE:'You rarely visit a branch.', SUSTAINABILITY_PREFERENCE:'You told us sustainability matters to you.', ALREADY_EV_OWNER:'You already drive an electric vehicle.', NOT_HOME_OWNER:'This product is for homeowners.', EXISTING_SOLAR:'You already have solar panels.', ALREADY_PAPERLESS:'You already receive digital statements only.', ALREADY_HOLDS_PRODUCT:'You already have this product with us.', MISSING_ENERGY_DATA:"We don't have your home energy usage data.", MISSING_MILEAGE:"We don't know your annual mileage.", MISSING_SUSTAINABILITY_PREFERENCE:"You haven't told us your sustainability preference.", THIN_TRANSACTION_HISTORY:'We only have a few months of your transactions.', CONFLICT_EV_WITH_FUEL_SPEND:'Our records show an electric vehicle, but you also spend on petrol or diesel.', MISSING_DEMOGRAPHICS:'Some of your basic profile details are missing.', EXISTING_INVESTMENTS:'You already hold investments with us.', HIGH_SAVINGS_BALANCE:"Your savings and investment balances are higher than most customers'.", EXISTING_BORROWING:'You already borrow with us (a personal loan or credit card).', GREEN_USE_CASE:'You have been spending on home improvements or shared bikes, which a green loan can fund.', NO_ELIGIBLE_USE_CASE:'We could not see a green purpose this loan could fund.',
};
export const human = (s:string) => s.toLowerCase().replaceAll('_',' ').replace(/^./, c=>c.toUpperCase());
export const reason = (s:string) => reasons[s] || human(s);
export const num = (n:unknown, digits=0) => typeof n === 'number' && Number.isFinite(n) ? new Intl.NumberFormat('en-GB',{maximumFractionDigits:digits}).format(n) : 'Unavailable';
export const pct = (n:number | null | undefined) => n == null ? 'Unavailable' : `${num(n*100,1)}%`;
export const date = (s:unknown) => typeof s === 'string' && /^\d{4}-\d{2}-\d{2}/.test(s) ? new Date(s.slice(0,10)+'T12:00:00').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric'}) : 'Unavailable';
export const statusLabel = (o:Opportunity) => o.needs_human_review ? 'Needs human review' : ({RECOMMENDED:'Recommended',RULED_OUT:'Ruled out',NOT_RECOMMENDED:'Below threshold',INSUFFICIENT_DATA:'Missing information'}[o.status]);
export const canAct = (o:Opportunity) => o.status === 'RECOMMENDED' && o.needs_human_review === false && Boolean(o.action);
export function assessmentSummary(o:Opportunity) {
  if(o.status==='RECOMMENDED'&&!o.needs_human_review)return `${statusLabel(o)} · ${pct(o.propensity)} interest`;
  const short:Record<string,string>={NOT_HOME_OWNER:'homeowners only',ALREADY_PAPERLESS:'already paperless',ALREADY_EV_OWNER:'existing EV owner',EXISTING_SOLAR:'existing panels',ALREADY_HOLDS_PRODUCT:'already held'};
  return statusLabel(o)+(o.rule_out_codes[0]?` · ${short[o.rule_out_codes[0]]||reason(o.rule_out_codes[0])}`:'');
}
export const energyMeaning:Record<string,string> = {GP01:'electricity for EV charging — added demand, not a saving',GP02:'household energy saved',GP03:'solar electricity generated and used at home'};
