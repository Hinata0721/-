'use strict';
const fs=require('node:fs');
const {scheduleIndex,classify}=require('./major-races.cjs');
const json=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const resultPath=process.argv[2],metadataPath=process.argv[3],calendarPath=process.argv[4],output=process.argv[5];
if(!resultPath||!metadataPath||!calendarPath||!output)throw Error('Usage: node select-major-programs.cjs RESULTS.json STAGES.json CALENDAR.json OUTPUT.json');
const idx=scheduleIndex(json(calendarPath)),meta=json(metadataPath),out={};
for(const r of json(resultPath).races){
  const key=[r.day,r.jcd,r.rno].join('/'), flags=classify(r,meta[key],idx);
  if(['SG','PG1','G1','G2'].includes(flags.grade))out[key]={...r,...flags,meeting:meta[key][0]};
}
fs.writeFileSync(output,JSON.stringify(out));
console.log(Object.keys(out).length);
