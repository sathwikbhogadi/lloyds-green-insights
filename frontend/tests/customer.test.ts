import test from 'node:test';
import assert from 'node:assert/strict';
import {canAct,num} from '../src/data.ts';
import type {Opportunity} from '../src/types.ts';
const option=(patch:Partial<Opportunity>={}):Opportunity=>({opportunity:'EV_FINANCE',product_id:'GP01',status:'RECOMMENDED',propensity:.22,confidence:.62,reason_codes:[],rule_out_codes:[],data_quality_codes:[],evidence:[],impact:[],action:'Explore EV options',model_version:'test',needs_human_review:false,...patch});
test('customer actions require a recommended product without human review',()=>{assert.equal(canAct(option()),true);assert.equal(canAct(option({needs_human_review:true})),false);for(const status of ['RULED_OUT','NOT_RECOMMENDED','INSUFFICIENT_DATA'] as const)assert.equal(canAct(option({status})),false);assert.equal(canAct(option({action:null})),false);});
test('customer figures distinguish zero from unavailable',()=>{assert.equal(num(0),'0');assert.equal(num(null),'Unavailable');assert.equal(num(NaN),'Unavailable');assert.equal(num(4928.65),'4,929');});
