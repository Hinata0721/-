'use strict';
const assert=require('node:assert/strict'),{train,conditional,card,triples,id,shape}=require('./conditional.cjs');
const rows=[];
for(let i=0;i<80;i++)for(const [jcd,result] of [[1,'1-3-4'],[1,'2-4-3'],[2,'1-4-3'],[2,'2-3-4']])rows.push({day:'2025-01-01',jcd,result});
rows.push({day:'2026-01-01',jcd:1,result:'6-5-4'});
const m=train(rows,'2026-01-01');
assert.equal(m.n,320);
assert.throws(()=>conditional(m,{day:'2025-12-31',jcd:1}),/lookahead/);
const row={day:'2026-01-01',jcd:1,win_probs:[.4,.3,.1,.1,.05,.05]};
for(const correction of [0,.25,.5,1]){
 const p=conditional(m,row,{correction});
 const s=shape(p);
 assert.ok(Math.abs(s.first[1]-.4)<1e-12);
 const c=card(p);
 assert.deepEqual([c.honmei.length,c.osae.length,c.ana.length,new Set(c.combos).size],[3,5,5,13]);
}
const h=conditional(m,row,{correction:1}),b=conditional(m,row,{correction:0});
const pair=(p,k)=>shape(p).pair[k]/shape(p).first[k[0]];
assert(pair(h,'13')>pair(h,'14'));
assert(pair(h,'24')>pair(h,'23'));
assert(Math.abs(pair(b,'13')-pair(b,'14'))<1e-10);
assert.throws(()=>conditional(m,row,{market:.5}),/missing odds/);
assert.equal(triples.length,120);assert.ok(id.has('654'));
console.log('PASS: cutoff, mass, 13 unique, 3/5/5, winner-conditioned reversal, odds guard');
