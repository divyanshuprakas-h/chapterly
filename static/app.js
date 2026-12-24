const el = id => document.getElementById(id)
let topic, deck=[], current=0, flipped=false
const make = (tag,text) => Object.assign(document.createElement(tag),{textContent:text})
function button(label, action){
  return Object.assign(make('button',label),{onclick:action})
}
async function request(url, options, message){
  el('status').textContent=message
  document.querySelectorAll('button').forEach(b=>b.disabled=true)
  try{
    const response=await fetch(url,{method:'POST',...options})
    const data=await response.json()
    if(!response.ok) throw Error(typeof data.detail==='string'?data.detail:'Please check your input.')
    el('status').textContent=''
    return data
  }catch(error){
    el('status').textContent=error.message
  }finally{
    document.querySelectorAll('button').forEach(b=>b.disabled=false)
  }
}
async function openPDF(file){
  if(file && file.size>4000000 && document.querySelector("#welcome small").textContent.includes("4 MB")){el("status").textContent="Choose a PDF up to 4 MB.";return}
  const body=new FormData()
  if(file) body.append('file',file)
  const data=await request(file?'/upload':'/sample',{body},'Reading and indexing your PDF…')
  if(!data) return
  if(topic?.pdfUrl) URL.revokeObjectURL(topic.pdfUrl)
  topic=data
  if(file) topic.pdfUrl=URL.createObjectURL(file)
  deck=[]
  el('review').textContent='Cards (0)'
  el('title').textContent=file?.name || 'Sound.pdf'
  el('meta').textContent=data.pages+' text pages · '+data.images+' diagrams'
  el('mode').textContent=data.mode
  el('welcome').hidden=true
  el('desk').hidden=el('change').hidden=el('start').hidden=false
  el('answers').replaceChildren()
  el('ideas').replaceChildren()
  if(data.sample){
    for(const q of ['How is the human voice produced?', 'When do we hear a distinct echo?', 'What happens when you pluck a stretched rubber band?']){
      el('ideas').append(button(q,()=>ask(q)))
    }
  }
  switchTab(false)
  el('question').focus()
}
el('upload').onclick=()=>el('file').click()
el('file').onchange=e=>{
  const file=e.target.files[0]
  if(file) openPDF(file)
  e.target.value=''
}
el('sample').onclick=()=>openPDF()
el('change').onclick=()=>{
  el('welcome').hidden=false
  el('desk').hidden=el('change').hidden=true
  el('mode').textContent='Study space'
  el('status').textContent=el('question').value=''
}
el('close').onclick=()=>document.querySelector('dialog').close()
async function ask(question){
  if(question.length<2 || el('change').disabled) return
  const data=await request('/chat',{headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question,topicId:topic.topicId,passages:topic.passages})},'Searching your chapter…')
  if(!data) return
  el('start').hidden=true
  el('question').value=''
  const article=make('article','')
  article.append(make('h2',question),make('p',data.answer))
  if(data.image){
    const img=Object.assign(new Image(),{src:data.image.url,alt:data.image.title})
    img.onclick=()=>{
      el('large').src=img.src
      document.querySelector('dialog').showModal()
    }
    article.append(img,make('small',data.image.title))
  }
  for(const source of data.sources){
    const details=make('details','')
    const link=Object.assign(make('a','Open original page ↗'),{
      href:(topic.pdfUrl || '/chapter/'+topic.topicId)+'#page='+source.pages[0],target:'_blank',rel:'noopener'})
    details.append(make('summary','Source · Page '+source.pages.join('–')),make('blockquote',source.text),link)
    article.append(details)
  }
  if(data.sources.length){
    const save=button('+ Save card',()=>{
      if(!deck.some(c=>c.question===question)) deck.push({...data,question})
      el('review').textContent='Cards ('+deck.length+')'
      save.textContent='✓ Saved'
    })
    article.append(save)
  }
  el('answers').append(article)
  article.scrollIntoView({block:'start',behavior:'smooth'})
}
document.querySelector('form').onsubmit=e=>{e.preventDefault();ask(el('question').value.trim())}
function switchTab(review){
  el('chat').classList.toggle('active',!review)
  el('review').classList.toggle('active',review)
  el('cards').hidden=!review
  el('conversation').hidden=review
  if(review){current=0;flipped=false;render()}
}
function render(){
  const area=el('cards')
  const item=deck[current]
  if(!item){area.textContent='Save an answer to start reviewing.';return}
  area.innerHTML=studyCard(item,flipped,current+1,deck.length,item.image?.url)
  if(flipped) area.append(make('p',item.question+' — '+item.answer))
  area.append(button(flipped?'Hide answer':'Reveal answer',()=>{flipped=!flipped;render()}))
  if(deck.length>1) area.append(button('Next card →',()=>{current=(current+1)%deck.length;flipped=false;render()}))
}
el('chat').onclick=()=>switchTab(false)
el('review').onclick=()=>switchTab(true)
