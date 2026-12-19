importScripts('./piper_phonemize.js')
let ready,ort,model,phon,output,version
async function init(){
 ort=await import('./ort.wasm.min.mjs')
 ort.env.wasm.numThreads=1
 ort.env.wasm.wasmPaths=new URL('.',self.location.href).href
 const buf=new Uint8Array(63221984)
 let offset=0
 for(let j=0;j<4;j++){
 const r=await fetch('./voice'+j+'.bin')
 if(!r.ok)throw Error('model '+r.status)
 const part=new Uint8Array(await r.arrayBuffer())
 buf.set(part,offset);offset+=part.length
 postMessage({status:'Đang tải giọng Việt · '+Math.floor(offset/760000)+'%'})
 }
 model=await ort.InferenceSession.create(buf,{executionProviders:['wasm']})
 postMessage({status:'Đang chuẩn bị giọng Việt…'})
 phon=await createPiperPhonemize({noInitialRun:true,noExitRuntime:true,print:s=>{if(s.startsWith('{'))output=JSON.parse(s).phoneme_ids},printErr:s=>console.warn(s),locateFile:f=>new URL('./'+f.split('/').pop(),location.href).href})
}
let seq=Promise.resolve()
onmessage=e=>{
 const {id,lines}=e.data;version=id
 if(!lines)return
 seq=seq.then(async()=>{
 await (ready??=init())
 for(let j=0;j<lines.length&&version===id;j++){
 output=null
 phon.callMain(['-l','vi','--input',JSON.stringify([{text:lines[j]}]),'--espeak_data','/espeak-ng-data'])
 if(!output?.length)throw Error('Không có âm vị')
 const result=await model.run({input:new ort.Tensor('int64',BigInt64Array.from(output,BigInt),[1,output.length]),input_lengths:new ort.Tensor('int64',BigInt64Array.of(BigInt(output.length)),[1]),scales:new ort.Tensor('float32',Float32Array.of(.5,1.03,.333),[3])})
 const audio=result[model.outputNames[0]].data.slice()
 if(audio.length<1000||!audio.some(x=>Math.abs(x)>.01))throw Error('Không có âm thanh')
 if(version===id)postMessage({id,audio,j,done:j===lines.length-1},[audio.buffer])
 }
 }).catch(err=>{console.error(err);postMessage({id,error:String(err)})})
}

