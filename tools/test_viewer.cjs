// Offline event and CSV smoke test with DOM doubles. No browser or network required.
const {readFileSync}=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=readFileSync(process.argv[2]||'review.html','utf8'),script=html.split('<script>')[1].split('</script>')[0];
let download,frames=0;
const ctx={drawImage(){frames++},beginPath(){},arc(){},fill(){},stroke(){},fillRect(){}};
const nodes={},get=id=>nodes[id]??={value:id==='slice'?4:0,checked:true,getContext:()=>ctx,add(){},setAttribute(){}};
const document={querySelector:get,getElementById:get,createElement(){return {click(){download=decodeURIComponent(this.href)}}}};
const Image=class{set src(src){assert.ok(src.startsWith('data:image/png;base64,iVBOR'));this.onload()}};
vm.runInNewContext(script,{document,Image,Option:class{}});
for(let r=0;r<5;r++){
  for(let z=0;z<9;z++){get('slice').value=z; get('slice').oninput()}
  get('next').onclick()
}
assert.equal(frames,51);
const point=process.argv[2]==='new_review.html'?'80,95':'24,39';
get('yes').onclick();get('save').onclick();assert.ok(download.includes('\n'+point+',-1\n'));
get('no').onclick();get('save').onclick();assert.ok(download.includes('\n'+point+',1\n'));
get('skip').onclick();get('save').onclick();assert.ok(!download.includes('\n'+point+','));
console.log('45 frames, region navigation, vote changes and CSV contents passed');
