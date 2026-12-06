'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {scheduleIndex,classify,fit}=require('./major-races.cjs');
const y='2025-12-16';
const schedule=scheduleIndex([{a:y,b:'2025-12-21',jcd:12,grade:'SG',type:'GP'},
 {a:'2025-12-26',b:'2025-12-31',jcd:24,grade:'PG1',type:'QC'},
 {a:'2025-11-25',b:'2025-11-30',jcd:22,grade:'SG',type:'CC'},
 {a:'2025-11-25',b:'2025-11-30',jcd:22,grade:'G2',type:'LCC'}]);
test('Grand Prix and Series are distinct on the same venue-day',()=>{
  const row={day:y,jcd:12};
  assert.deepEqual(classify(row,['GP','トライアル1'],schedule),{grade:'SG',tag:'GP_MAIN',phase:'trial1'});
  assert.deepEqual(classify(row,['GP','トライアル2'],schedule),{grade:'SG',tag:'GP_MAIN',phase:'trial2'});
  assert.deepEqual(classify(row,['GP','GP優勝戦'],schedule),{grade:'SG',tag:'GP_MAIN',phase:'final'});
  assert.deepEqual(classify(row,['GP','優勝戦'],schedule),{grade:'SG',tag:'GP_SERIES',phase:'final'});
});
test('Queen series and inseparable mixed events are not folded into major or ordinary performance',()=>{
  assert.equal(classify({day:'2025-12-30',jcd:24},['QC','S戦準優勝戦'],schedule).grade,'G3-series');
  assert.equal(classify({day:'2025-11-30',jcd:22},['チャレンジカップ','優勝戦'],schedule).grade,'mixed');
});
test('ordinary round labels distinguish semifinal from final and previous-date-only probabilities normalize',()=>{
  const empty=scheduleIndex([]);
  assert.equal(classify({day:y,jcd:1},['ord','準優勝戦'],empty).phase,'semifinal');
  const target={jcd:12,grade:'SG',tag:'GP_MAIN',phase:'trial2'};
  const rows=[{day:'2024-12-21',jcd:12,grade:'SG',tag:'GP_MAIN',phase:'trial2',result:'1-3-2'},
    {day:'2024-01-01',jcd:12,grade:'control',tag:'control',phase:'preliminary',result:'1-2-3'}];
  const a=fit(rows,'2025-01-01').predict(target);
  const b=fit([...rows,{...rows[0],day:'2025-01-01',result:'6-5-4'}],'2025-01-01').predict(target);
  assert.deepEqual(a,b);
  for(const xs of Object.values(a))assert.ok(Math.abs(xs.reduce((n,p)=>n+p,0)-1)<1e-12);
});
