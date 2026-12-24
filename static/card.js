// Render the same study card in the review deck and in the demo.
function studyCard(item, reveal, number, total, picture) {
  const escape = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
  function lines(text, width, max) {
    const result = ['']
    for(let word of text.split(/\s+/)){
      if(word.length > width) word = word.slice(0,width-1)+'…'
      if(result.at(-1).length + word.length + 1 > width) result.push('')
      result[result.length-1] = (result.at(-1)+' '+word).trim()
    }
    if(result.length > max) result[max-1] = result[max-1].slice(0,width-2)+'…'
    return result.slice(0,max)
  }
  const row = (s,x,y,size,fill='#182d29',family='Arial') =>
    `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" font-family="${family}">${escape(s)}</text>`
  const show = reveal && picture
  const title = lines(item.question,46,2)
  const body = lines(item.answer,show?37:64,6)
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 590" width="1120" height="590">
    <rect width="1120" height="590" rx="32" fill="${reveal?'#ffffff':'#143f36'}"/>
    <rect x="50" y="42" width="166" height="42" rx="21" fill="#d8f692"/>
    ${row(reveal?'ANSWER':'RECALL',90,70,19)}
    ${row('CARD   '+number+'  /  '+total,918,70,20,reveal?'#146754':'#d8f692')}
    ${title.map((s,i)=>row(s,50,158+i*54,43,reveal?'#182d29':'white','Georgia')).join('')}
    ${reveal?body.map((s,i)=>row(s,50,274+i*39,30,'#264b41','Georgia')).join(''):row('Try answering before you flip the card.',50,340,29,'#b3d9c4')}
    ${show?`<image x="687" y="204" width="368" height="310" href="${escape(picture)}"/>`:''}
    <path d="M50 502H620" stroke="#9bb6a8"/>
    ${row(reveal?'PDF   /   Page '+item.sources[0].pages.join('–'):'CHAPTERLY   /   STUDY DECK',50,551,21,reveal?'#146754':'#d8f692')}
  </svg>`
}
if(typeof module !== 'undefined') module.exports = studyCard
