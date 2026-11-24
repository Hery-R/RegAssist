"""Un mini-règlement au format HTML EUR-Lex, avec toutes les structures que gère le parser."""


def point(label: str, text: str) -> str:
    """Un point « a) texte » : tableau à deux cellules, comme sur EUR-Lex."""
    return f'<table><tbody><tr><td><p class="oj-normal">{label}</p></td><td><p class="oj-normal">{text}</p></td></tr></tbody></table>'


# 10 définitions longues : l'article 2 dépasse la taille max et sera découpé par point.
DEFINITIONS = "".join(
    point(f"{i})", f"«terme {i}», une définition assez longue. " * 5) for i in range(1, 11)
)

HTML = f"""<html><body>
<div class="eli-subdivision" id="rct_1">{point("(1)", "Considérant un.")}</div>

<div id="cpt_I">
  <p class="oj-ti-section-1">CHAPITRE I</p>
  <div class="eli-title" id="cpt_I.tit_1"><p class="oj-ti-section-2">Dispositions générales</p></div>
  <div class="eli-subdivision" id="art_1">
    <p class="oj-ti-art">Article 1</p>
    <div class="eli-title" id="art_1.tit_1"><p class="oj-sti-art">Objet</p></div>
    <p class="oj-normal">Le présent règlement fixe des règles<span class="oj-super oj-note-tag">(1)</span>.</p>
  </div>
  <div class="eli-subdivision" id="art_2">
    <p class="oj-ti-art">Article 2</p>
    <div class="eli-title" id="art_2.tit_1"><p class="oj-sti-art">Définitions</p></div>
    <p class="oj-normal">Aux fins du présent règlement, on entend par:</p>
    {DEFINITIONS}
  </div>
</div>

<div id="cpt_III">
  <p class="oj-ti-section-1">CHAPITRE III</p>
  <div class="eli-title" id="cpt_III.tit_1"><p class="oj-ti-section-2">Droits</p></div>
  <div id="cpt_III.sct_3">
    <p class="oj-ti-section-1">SECTION 3</p>
    <div class="eli-title" id="cpt_III.sct_3.tit_1"><p class="oj-ti-section-2">Effacement</p></div>
    <div class="eli-subdivision" id="art_17">
      <p class="oj-ti-art">Article 17</p>
      <div class="eli-title" id="art_17.tit_1"><p class="oj-sti-art">Droit à l'effacement</p></div>
      <div id="017.001">
        <p class="oj-normal">1.   La personne a le droit d'obtenir l'effacement lorsque:</p>
        {point("a)", "les données ne sont plus nécessaires;")}
        {point("b)", "la personne retire son consentement.")}
      </div>
      <div id="017.002"><p class="oj-normal">2.   Le responsable informe les tiers.</p></div>
    </div>
  </div>
</div>

<div class="eli-container" id="anx_VIII">
  <p class="oj-doc-ti">ANNEXE VIII</p>
  <p class="oj-doc-ti">Informations à fournir</p>
  <p class="oj-ti-grseq-1">Section A - Par les fournisseurs</p>
  {point("1.", "le nom du fournisseur; " * 30)}
  {point("2.", "l'adresse du fournisseur; " * 30)}
  <p class="oj-ti-grseq-1">Section B - Par les déployeurs</p>
  {point("1.", "le nom du déployeur; " * 30)}
</div>
</body></html>"""
