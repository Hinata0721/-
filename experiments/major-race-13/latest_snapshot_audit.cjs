'use strict';
// Historical replay only: node latest_snapshot_audit.cjs DAY LIVE_JSONL ODDS_JSONL RESULT_JSON
const fs = require('node:fs');
const [day, live, odds, result] = process.argv.slice(2);
if (!/^\d{4}-\d\d-\d\d$/.test(day ?? '') || !result) throw Error('Expected date and three saved files');
const track = new Set([7,18]); // G1 meetings at Gamagori and Tokuyama, Dec 7–8, 2026.
const read = p => fs.readFileSync(p,'utf8');
const rows = p => read(p).trim().split('\n').filter(Boolean).map(JSON.parse)
  .filter(x=>x.day===day&&track.has(Number(x.jcd)));
const code = r => Number(r.jcd)+'-'+Number(r.rno);
const when = t => /^\d\d:\d\d$/.test(t) ? Date.parse(day+'T'+t+':00+09:00') : NaN;
const combos = new Set();
for(let a=1;a<=6;a++)for(let b=1;b<=6;b++)for(let c=1;c<=6;c++)
  if(a!==b&&a!==c&&b!==c)combos.add([a,b,c].join('-'));
const actual=JSON.parse(read(result)), book=new Map(), final=new Map();
for(const o of rows(odds)){
  const valid=Object.entries(o.odds3t??{});
  if(valid.length!==120||!valid.every(([k,x])=>combos.has(k)&&Number.isFinite(Number(x))&&Number(x)>0))continue;
  const at=when(o.at); if(!Number.isFinite(at))continue;
  const k=code(o);
  if(!book.has(k))book.set(k,[]);
  book.get(k).push({at,valid});
}
for(const r of rows(live)){
  const k=code(r), cutoff=when(r.deadline)-300000, at=Date.parse(r.at), picks=r.combos?.slice(0,13);
  if(!r.evidence?.complete||r.evidence.ex_n!==6||r.version!=='2.1'||r.model!=='main'||
     !Number.isFinite(cutoff)||!Number.isFinite(at)||at>cutoff||cutoff-at>900000||
     final.get(k)?.at>=at||!picks||new Set(picks).size!==13||!picks.every(x=>combos.has(x)))continue;
  const o=(book.get(k)??[]).filter(v=>v.at<cutoff&&cutoff-v.at<=900000).sort((a,b)=>b.at-a.at)[0];
  const y=actual[k]?.tri;
  if(!o||!combos.has(y))continue;
  const top=[...o.valid].sort((a,b)=>Number(a[1])-Number(b[1])||a[0].localeCompare(b[0])).slice(0,13);
  final.set(k,{at,site:picks.includes(y),market:top.some(a=>a[0]===y)});
}
const f=[...final.values()];
console.log(JSON.stringify({day,settled:Object.keys(actual).filter(x=>track.has(Number(x.split('-')[0]))).length,
  paired:f.length,site:f.filter(x=>x.site).length,market:f.filter(x=>x.market).length}));
