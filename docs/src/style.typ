#let author = "Siddarth Velan"
#let event = "IICPC Winter AI Hackathon, GPU Optimisation Track"

#let base(body) = {
  set page(paper: "a4", margin: 2.5cm)
  set text(font: "New Computer Modern", size: 11pt)
  set par(justify: true)
  show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, text(14pt, weight: "bold")[#if it.numbering != none [#counter(heading).display(it.numbering) ]#it.body])
  show heading.where(level: 2): it => block(above: 1.2em, below: 0.6em, text(12pt, weight: "bold", it.body))
  body
}

#let titleblock(title, sub) = {
  align(center)[
    #text(17pt, title) \
    #v(0.2em)
    #author \
    #sub
  ]
  v(1em)
}

#let doc(title, body) = {
  set document(title: title, author: author)
  show: base
  titleblock(title, event)
  body
}
