# Deck online da defesa: interfaces congeladas (F1 a F4) e componentes

Fontes do deck novo (`text/slides/defesa_online.html`, gerado e autossuficiente). O deck auditado
`text/slides/defesa.html` não é tocado, salvo a reinjeção das figuras pelo gerador (que usa a saída padrão, inalterada).

## Como montar e verificar

```
python scripts/montar_deck_online.py              # escreve text/slides/defesa_online.html
python scripts/montar_deck_online.py --verificar  # compara a montagem com o arquivo em disco (sai com 1 se diferir)
python scripts/montar_deck_online.py --estrito    # exige os 50 quadros e as 26 reservas
python scripts/figuras_deck_svg.py --verificar text/slides/defesa.html   # deck antigo em sincronia com o gerador
python -m pytest tests/test_defesa_online.py tests/test_defesa_html.py tests/test_figuras_deck_svg.py -q
```

Variante pública (GitHub Pages): `python scripts/montar_deck_online.py --publico --saida <pasta>/index.html` troca só
Q01 e Q50 pelos fragmentos de `quadros/publico/` (capa com "Marco Jardim"; agradecimentos só a instituições, sem nomes de
pessoas). Ids, passos, aprofundamentos e os demais 48 quadros e as 26 reservas saem idênticos. `--publico` sem `--saida`
é recusado, para não sobrescrever o deck da defesa. Variante sem fragmento correspondente em `quadros/` é erro.

A montagem é determinística (UTF-8 sem BOM, LF). Por enquanto ela aceita fragmentos faltantes (modo
provisório): só entram os arquivos que existem em `quadros/` e `reservas/`, na ordem de `ordem.yaml`.
O glossário é lido de `text/slides/defesa.html` (`dl#lista-glossario`, `div.gl > dt[data-chave] + dd.def`);
não há cópia editável. Nenhuma figura é desenhada à mão: as três vêm de `scripts/figuras_deck_svg.py`
(`render_all(anotacoes=True, variante="online")`, seção "Figuras").

Verificação no navegador: abrir `defesa_online.html?verificar=1` e ler `document.documentElement.dataset.estouro`
(número de achados) e `window.__estouros` (lista). Desde a passada final mede também: item do glossário cortado
(`glossario`), canto encostando em texto do corpo ou do rodapé (`canto`) e textos que se tocam dentro de SVG desenhado à
mão, como as chamadas da espinha (`svg-texto`; faixa de 72% da letra, figuras do gerador fora) e, no mapa, texto que
cruza ou encosta numa linha, fio, colchete ou borda de retângulo que não seja o do próprio nó (`svg-linha`; contorno de
cada forma com traço amostrado ao longo do caminho, faixa da letra do alto das maiúsculas ao pé das descendentes; os
selos de objetivo ficam de fora). Mede, por quadro e por
passo, estouro do quadro e dos blocos,
elemento fora do palco, cabeçalho sobre o corpo, elemento do cabeçalho que passa da sua caixa (como a marca de
posição do progresso no último quadro), texto do corpo sobreposto a outro texto (faixa da letra, 72% do tamanho, sem a
entrelinha; `.sr`, SVG, modelos e conteúdo oculto ficam de fora; um achado por quadro e passo), piso de letra
(`--fs-piso`, 1,7u, também dentro dos SVG, pela matriz de tela) e, nas reservas, o botão de retorno (mostrado com o
rótulo "Q27" sobre cada página: não pode cobrir texto nem sair do palco). Os 50 quadros e as 26 reservas dão zero
achados em 1920 × 1080 e 1280 × 720, no Chrome e no Edge.

## Arquivos

| Arquivo | Papel |
|---|---|
| `tokens.css` | só variáveis (cor, fonte, escala, traço, duração). Único lugar com literal de cor |
| `deck.css` | componentes; só lê `var(--...)` |
| `deck.js` | estado, passos, pilha, aprofundamento, glossário, índice, mapa, prévia, `?verificar=1` |
| `protocolo.js` | envelope, três transportes, deduplicação (palco e console) |
| `espinha.svg` | mapa-espinha, fonte única (viewBox 1010 × 382) |
| `ordem.yaml` | ordem Q01 a Q50, blocos e tempos, termos de rodapé (`estreia`, `retorno`), `excecao_numeros`, destinos do mapa, reservas |
| `modelo_deck.html` | esqueleto do palco com marcadores `<!--QUADROS-->`, `<!--GLOSSARIO-->` etc. |
| `quadros/Qnn.html` | um `<section>` por quadro (Q01 a Q50) |
| `reservas/Rnn.html` | um `<section>` por reserva (R01 a R26), com uma `.pagina` por página |
| `notas/` | notas do console (outra frente; não tocada aqui) |

## Sistema visual (resumo dos tokens)

- Escala em u (1u = 1% da largura do palco; piso absoluto `--fs-piso` 1,7u, 16 px quando a plateia vê o palco a 960 px):
  `--fs-display` 16 (número em destaque), `--fs-ancora` 6 (número-âncora), `--fs-numero-apoio` 3,6, `--fs-capa` 4,3,
  `--fs-titulo` 3,4, `--fs-titulo-longo` 2,9 (títulos com mais de 80 caracteres), `--fs-subtitulo` 2,8, `--fs-corpo` 2,6,
  `--fs-secundario` 2,1, `--fs-selo` 1,9, `--fs-minimo` 1,8 (rodapé de glossário, rótulo do bloco).
- Cores novas: `--cor-fio` (divisórias e trilho do progresso, decorativo), `--cor-sobre-marca` (texto claro sobre a
  faixa da capa, 7,8:1). As demais seguem a seção 2.1 do projeto; os pares de contraste são calculados pelo teste.
- Cabeçalho: título à esquerda (até 73u) e, à direita, o **indicador de progresso** (14u): rótulo do bloco
  (`ordem.yaml`, `blocos.*.rotulo`) e um trilho com um segmento por bloco, de largura proporcional ao tempo do bloco;
  blocos já passados em `--cor-esmaecida`, o atual preenchido em `--cor-destaque` até a posição do quadro (meio do seu
  tempo dentro do bloco), com uma marca. Gerado pela montagem em todo quadro, salvo a capa; `aria-hidden`.
  O identificador (`Q27`) continua no canto inferior direito, para conferir as duas janelas.
- A miniatura do mapa saiu do cabeçalho (no tamanho do canto não era legível). O modo `mini` continua em
  `espinha_svg(..., "mini", mini=True)` para quem precisar.

## Fragmento de quadro

```html
<section class="quadro" id="Q27" data-tipo="principal" data-bloco="III.3" data-origem="S14"
         data-etapas="fila parada" data-passos="4" data-termos="O1|O2|O3|O4|ASR|post hoc|IC|meta">
  <header><h2 class="titulo">...</h2></header>
  <div class="corpo cols-figura">
    <div class="coluna-figura">
      <figure class="figura" data-figura="curva_esforco" data-revelar="O1 meta-23|O3|O2 O4|ASR">
        <!-- FIGURA:curva_esforco --><!-- /FIGURA:curva_esforco -->
      </figure>
      <p class="linha-figura" data-passo="4">...</p>
    </div>
    <div class="lateral"> ... cartão de número-âncora ... </div>
  </div>
  <footer class="pe">
    <p class="ressalva selo"><span class="rotulo-selo">Condições</span>
      <span class="cond" data-cond="estimativa-pontual">...</span> · ...</p>
    <!-- GLOSSA -->
  </footer>
  <template class="aprofundamento" data-id="Q27.o3" data-alvo="[data-serie='O3'],.barra[data-fila='O3']" data-reserva="R08">
    <h3>rótulo acessível e título do cartão</h3><p>texto do cartão</p>
  </template>
</section>
```

Atributos do `<section>`:

- `id`, `data-tipo` (`principal` | `abertura` | `reserva`), `data-bloco` (chave de `ordem.yaml`) e
  `data-origem` (S do deck auditado, separados por espaço) devem coincidir com `ordem.yaml`; a montagem falha se divergirem.
- `data-passos` (1 a 6): número de passos. Todo `data-passo="n"` e toda lista de revelação têm de caber nele.
- `data-termos`: termos do glossário usados no quadro, separados por `|`, com o texto de `data-chave` do
  glossário (a montagem troca por slugs no HTML final). O rodapé não vem daqui: vem de `estreia` e `retorno` em `ordem.yaml`.
- `data-etapas`: etapas da espinha ligadas ao quadro (obrigatório a partir de Q08).
- `data-capa`: layout de capa. `data-respiro`: quadro de respiro. `data-rotulo-indice`: rótulo curto no índice (padrão: o título).

Marcadores e elementos que a montagem preenche, **em quadros e em reservas** (`_componentes`; o fragmento traz o elemento
vazio; se não vier vazio, a montagem falha):

- `<!-- FIGURA:nome -->...<!-- /FIGURA:nome -->`: SVG do gerador (`curva_esforco`, `incerteza_ordenacoes`, `curva_fusoes`).
- `<figure class="mapa" data-espinha="completo|contraste|linha|fluxo|mini" ...><!-- ESPINHA --></figure>`
  com `data-acesa="id id"`, `data-esmaecer="id"`, `data-revelar-etapas="a b|c|d"` (revelação cumulativa por passo) e
  `data-acender="a|b c"` (acende cumulativamente por passo; usado em `fluxo`).
- `<!-- GLOSSA -->`: rodapé de glossário (no máximo 3 termos; termo definido por `<dfn>` no corpo sai do rodapé).
- `<!-- LOGO_UFRJ -->`: logotipo como URI `data:` (a única imagem permitida).
- `<span class="fila" data-fila="O3"></span>`, `<span class="incerteza" data-estado="..."></span>`,
  `<div class="grade-unidades" ...></div>` e o `style="--frac:..."` das barras: ver "Componentes".

## Componentes para reduzir a carga de números (seção 9 do projeto)

Todos só leem tokens; os desenhos gerados vêm dos mesmos números que aparecem como texto no quadro.

1. **Cartão de número-âncora** (`.ancora[data-ancora]`). Os quatro números-âncora usam sempre este componente, na
   coluna lateral direita (`.lateral`), com fio superior em `--cor-marca`: `data-ancora="36"`, `"125-501"`, `"4-21"`,
   `"42,5"`. Dentro dele: `.ancora-cabeca` (a unidade de medida, por exemplo "revisões para recuperar 23 pares
   verdadeiros") e as barras ou as linhas `.ancora-linha[data-classe="verdadeiro|falso"]` com `<b class="valor">` em
   `--fs-ancora`. O teste confere que, no corpo dos quadros principais, toda ocorrência de 125 ou 501, de "21 falsos
   positivos" ou "4 das 25", de "36 pares verdadeiros abaixo do corte" e de 42,5 está dentro do componente de mesma chave
   (título, selo e aprofundamentos ficam fora da regra).
2. **Barras de comparação em escala** (`.barras[data-max]` > `.barra[data-fila][data-valor]`). A montagem grava em cada
   barra `style="--frac:valor/max"` (4 casas) e a CSS desenha `.barra-cheia` com essa fração; `data-valor` em formato de
   máquina (`2521`, `16.0`) e o texto `.valor` em formato brasileiro, conferidos entre si pelo teste. Cada barra traz a
   etiqueta da sua fila e entra no passo de `data-passo`. `.barra.principal` usa o número em `--fs-ancora`.
   ```html
   <div class="barras" data-max="501">
     <div class="barra" data-fila="O1" data-valor="501" data-passo="1"><span class="fila" data-fila="O1"></span>
       <span class="barra-linha"><span class="barra-cheia"></span><b class="valor">501</b></span></div>
   </div>
   ```
   **Barra de rótulo livre** (o que não é fila: "ASR", "passo 6", "passo 11"): no lugar de `data-fila`, a barra leva
   `data-tom` e um `<span class="rotulo-barra">` com o texto. Tons (`TONS` na montagem): `neutro` (`--cor-esmaecida`,
   número em `--cor-tinta`), `destaque` (`--cor-destaque`), `alerta` (`--cor-alerta`), `asr` (`--cor-asr`, a mesma cor do
   ASR nas figuras) e `marca`. Uma barra tem `data-fila` ou `data-tom`, nunca os dois; filas e rótulos livres podem
   conviver no mesmo `.barras`. Dentro de `.barras[data-max]` não se escreve `--frac` nem `style` à mão (a montagem
   falha); barras fora desse contêiner não são tocadas, para não quebrar fragmentos antigos.
   ```html
   <div class="barras" data-max="100">
     <div class="barra" data-tom="neutro" data-valor="95.0" data-passo="1"><span class="rotulo-barra">passo 6</span>
       <span class="barra-linha"><span class="barra-cheia"></span><b class="valor">95,0%</b></span></div>
     <div class="barra principal" data-tom="destaque" data-valor="42.5" data-passo="3"><span class="rotulo-barra">passo 11</span>
       <span class="barra-linha"><span class="barra-cheia"></span><b class="valor">42,5%</b></span></div>
   </div>
   ```
3. **Grade de unidades** (`<div class="grade-unidades" data-total="25" data-destaque="4" data-colunas="5"
   data-rotulo-destaque="par verdadeiro" data-rotulo-resto="falso positivo" [data-forma-resto="x|vazio"]
   [data-tom-destaque="destaque|alerta|marca"]></div>`). A montagem desenha um símbolo por unidade: as `data-destaque`
   primeiras como círculo cheio (`--cor-destaque` por padrão; `data-tom-destaque="alerta"` ou `"marca"` muda a cor) e as
   demais conforme `data-forma-resto`:
   - `x` (padrão): "×" em `--cor-falso-positivo`, **só quando o resto é erro** (as 21 aceitações falsas de Q32);
   - `vazio`: círculo vazado neutro (contorno `--cor-esmaecida`, miolo `--cor-fundo`) para "os demais", quando o resto
     não é erro ("16 dos 36", "15 dos 40"). A chave usa o mesmo símbolo.
   `data-total` e `data-destaque` têm de aparecer como texto no mesmo quadro (teste). Largura por `--grade-largura`
   (padrão 26u). Exemplo: `<div class="grade-unidades" data-total="40" data-destaque="15" data-colunas="10"
   data-forma-resto="vazio" data-rotulo-destaque="aceito pelo corte" data-rotulo-resto="não aceito pelo corte"></div>`.
4. **Marcador de incerteza de três estados** (`<span class="incerteza" data-estado="reduziu|pontual|nao-reduziu">`).
   A montagem desenha uma linha da figura de incerteza em miniatura: IC com zero tracejado e mediana. `reduziu`: IC
   inteiro abaixo de zero, mediana cheia; `pontual`: redução só na estimativa pontual, IC inclui zero, mediana vazada;
   `nao-reduziu`: mediana à direita do zero, em cinza. Os intervalos exatos ficam no aprofundamento e no console. Em Q27
   o marcador `pontual` acompanha o chip "estimativa pontual" do selo.
5. **Etiqueta de fila** (`<span class="fila" data-fila="O3"></span>`). A montagem escreve a amostra do traço (o mesmo
   padrão de `traco_online()` do gerador, na mesma escala), a sigla e o nome curto de `NOME_FILA` do gerador:
   "O1 · escore", "O2 · nota final", "O3 · probabilidade", "O4 · recalibrada", "F4 · fusão", "F3 · fusão com MACD".
   A cor vem de `--cor-o1` a `--cor-f4` por `[data-fila]`. Nunca a sigla sozinha no corpo de um quadro principal
   (teste; título e selo isentos). `.etiquetas` empilha etiquetas que servem de legenda.
6. **Quadro de respiro** (`<section ... data-respiro="1">`): sem número novo; `.corpo` com
   `<p class="conclusao">` (a conclusão em uma frase, 3,8u, fio de destaque à esquerda) e
   `<figure class="mapa" data-espinha="linha" data-acesa="..."><!-- ESPINHA --></figure>` (miniatura sem texto, 30u).
   Pode também ser o último passo do último quadro do sub-bloco.
7. **Taxa como apoio** (`.taxa` > `.taxa-valor` + `.taxa-ic`): a taxa vem depois da frequência natural e em tamanho
   menor (Q32: "4 das 25 aceitações eram pares verdadeiros" antes de "VPP de 16,0%").
8. **Fluxo com contagens** (`.fluxo` > `.no-fluxo`): sequência de nós com setas desenhadas pela CSS entre irmãos.
   Cada nó tem um `<b class="valor">` opcional (número em formato brasileiro, um só) e um `<span class="rotulo-fluxo">`
   obrigatório; `data-tom` (os mesmos tons das barras) colore o fio à esquerda e o número; `data-passo` revela o nó e a
   seta que chega nele. A coluna do número tem largura mínima em algarismos (`ch`, algarismos tabulares, alinhados à
   direita): 3 por padrão, `data-digitos="4"` ou `"5"` no `.fluxo` para 2.522 ou 61.485, sem encostar no texto e
   alinhando o texto dos nós numa coluna vertical. Ramificação: um `.ramos` dentro do `.fluxo` empilha fluxos paralelos
   com uma chave e uma seta para cada ramo. `data-orientacao="vertical"` empilha os nós com setas para baixo. A montagem
   valida tom, valor e rótulo.
   ```html
   <div class="fluxo">
     <div class="no-fluxo" data-tom="neutro"><span class="rotulo-fluxo">abaixo do corte</span></div>
     <div class="ramos">
       <div class="fluxo">
         <div class="no-fluxo" data-tom="asr" data-passo="1"><b class="valor">344</b><span class="rotulo-fluxo">potenciais pares ao LLM</span></div>
         <div class="no-fluxo" data-tom="asr" data-passo="2"><b class="valor">25</b><span class="rotulo-fluxo">aceitações</span></div>
       </div>
       <div class="fluxo"><div class="no-fluxo" data-passo="1"><b class="valor">96</b><span class="rotulo-fluxo">ao revisor humano</span></div></div>
     </div>
   </div>
   ```
9. **`<code>`** (`MATCH`, `NONMATCH`, `UNSURE`, nomes de pacote): `--fonte-mono` (Cascadia Mono, Consolas), 600,
   `--cor-marca` sobre `--cor-superficie`, sem quebra de linha; tamanho `max(.92em, piso)`, nunca abaixo de 1,7u. No
   título o fundo é `--cor-superficie-destaque`; no selo e no rodapé, sem fundo. Basta escrever `<code>NONMATCH</code>`.
10. **Fantasma** (`data-fantasma`, no elemento com `data-passo` ou num ancestral, inclusive no `<figure>` de figura do
    gerador): o que ainda não entrou reserva o lugar desde o passo 1, sem deixar meia tela em branco e sem deslocar
    nada quando entra (só opacidade e cor, regra 2.5).
    - `data-fantasma` ou `data-fantasma="esmaecido"` (padrão desde a passada final): mostra a composição final apagada
      (18%; 16% dentro de SVG), em qualquer profundidade sob o dono. Em séries de figura é sempre esmaecido.
    - `data-fantasma="moldura"`: mostra só a caixa vazia (contorno tracejado em `--cor-fio`), com o conteúdo oculto; só
      para o próprio elemento ou para os filhos diretos do dono. A revisão visual leu a moldura vazia como "não
      carregou"; nenhum quadro a usa hoje.
    - Mapas com `data-revelar-etapas` (Q08) mostram as etapas que ainda não entraram a 14%, pela mesma razão.
    O `deck.js` acrescenta `fantasma-moldura` ou `fantasma-esmaecido` aos elementos `.por-revelar`; a impressão, o estado
    final e `?verificar=1` ignoram o fantasma (elemento por revelar não entra na medição de letra).
    ```html
    <div class="cols-figura" data-fantasma>
      <p class="frase">A ordem da fila reduziu as revisões.</p>
      <div class="ancora" data-ancora="125-501" data-passo="2">...</div>
    </div>
    <figure class="figura" data-figura="curva_esforco" data-revelar="O1 meta-23|O3|O2 O4|ASR" data-fantasma="esmaecido">...</figure>
    ```

Galeria dos componentes: o script de verificação monta uma página com o modelo, o CSS e o JS reais e as partes geradas
por `_componentes` (grade com resto vazado, barras de rótulo livre, fluxo, `<code>`, fantasmas); as capturas `v3_galeria_*`
ficam em `%TEMP%\opencode\deck_online\` (fora do repositório).

### Contrato T-DENS

Por passo, contam-se os números visíveis fora de figura (SVG), do selo, do rodapé de glossário, dos aprofundamentos,
do indicador e dos elementos `aria-hidden`; o título conta no passo 1. Não contam o nível do intervalo ("IC 95%"),
anos de citação entre parênteses e identificadores (O3, Q27). Regras: (a) no máximo três números **novos** em cada
passo, sempre; (b) no máximo três números **visíveis** em cada passo (acumulados), salvo `excecao_numeros` com o motivo
em `ordem.yaml` (Q06, Q09, Q32, Q34, Q46 e outros, cada um com o motivo). Também fazem parte do contrato a etiqueta
obrigatória das filas e o componente de âncora (itens 1 e 5).

**Etiqueta compacta de fila** (revisão visual, S1): `<span class="fila" data-fila="O3" data-forma="curta"></span>` vira
só amostra e sigla (sem "· nome"). Vale apenas em texto corrido (`.lista-marcas li`, `.frase`, `.nota-apoio`, `.legenda`,
`.caminho`, `p.destaque`) e só depois que a etiqueta completa da mesma fila já apareceu num quadro principal anterior ou
antes no mesmo quadro; legendas, barras, cartões e cargas usam a completa. O teste
`test_comp_etiqueta_curta_so_em_texto_corrido_depois_da_completa` confere as duas condições; a regra "sigla de fila só
dentro de etiqueta" não muda. A etiqueta completa é `amostra · <b>O3</b><span class="sep-fila"> · </span><span
class="nome-fila">probabilidade</span>`: nos cartões de carga (Q29) o nome desce para a segunda linha sem o separador.

## Fase 4: acabamento, reservas e retorno

Componentes e regras acrescentados na fase de acabamento. O fragmento não leva `style` quando um componente resolve;
as exceções são propriedades personalizadas de medida (`style="--largura:46"` em `svg.ilustracao`).

**Bolinhas de passo e id.** A montagem põe no fim de cada seção `<div class="canto" aria-hidden="true">` com
`<span class="passos-ind">` (uma `<i>` por passo, só quando há mais de um; nas reservas, uma por `.pagina`) e o
`<span class="id-quadro">`. O `deck.js` marca `.atual` (passo corrente) e `.visto` (já vistos). O console lê o mesmo de
`snapshot().passo` e `.passos` (ou `DefesaDeck.passos()`), sem mudar o envelope.

**Retorno das reservas.** O palco tem um botão único `<button id="retorno-reserva" class="retorno-reserva"
data-controle="voltar">← voltar a <span class="retorno-id"></span></button>`, no canto superior direito (as reservas
não têm o bloco de progresso). Aparece só numa reserva com origem empilhada e devolve ao mesmo quadro e passo (e reabre
o cartão de onde a reserva saiu, como Esc). Fica oculto na prévia e na impressão. O estado leva o campo `retorno`
(seção "Protocolo").

**Estilos de reserva** (para os fragmentos de `reservas/`):
- `<p class="abertura-reserva">` primeira frase da página, em `--cor-marca`;
- `<table class="tabela-reserva">` com `thead th` (cabeçalho com fio inferior), `tbody th[scope=row]` (rótulo da linha),
  `td.num` ou `td[data-num]` (alinhado à direita, algarismos tabulares), `tr.destacada` (fundo de destaque);
- listas `ul`/`ol` e `h3` dentro de `.pagina`, `.pagina .duas-colunas`;
- `button[data-ir="R07"]` salto entre reservas (ganha "↗"; os botões do índice e das ocorrências do glossário não).

**Listas e cartões.**
- `<ul class="lista-marcas">` com `<li data-marca="sim|nao|pendente">` (✓ em `--cor-destaque`, ✗ em `--cor-alerta`, ☐
  vazado); `.lista-marcas.compacta` (letra 2,4u) para listas longas ou com etiquetas de fila no texto.
- `<div class="par-cartoes">` (`.tres` para três) com `<div class="cartao">` e `<p class="cartao-titulo">`;
  `data-tom-fila="O3"` ou `data-fila="F4"` pinta o fio superior; `.ancora.compacta` cabe num cartão. Com `data-fantasma`
  no `.par-cartoes`, os cartões dos passos seguintes reservam o lugar. O fantasma só vale para o próprio elemento e para
  os filhos diretos do dono: uma linha que entra dentro de um cartão já visível aparece só no seu passo, sem moldura.
- Número de cartão: a montagem acrescenta `.numero-longo` (5 caracteres, como "0,846" e "11,2%") e
  `.numero-muito-longo` (6 ou mais).

**Escalas.**
- Régua: `<div class="regua" data-min="0" data-max="100"><span class="regua-marca" data-valor="25">…</span>
  <span class="regua-faixa" data-de="10" data-ate="60"></span></div>`; `data-pos`, `data-pos-de` e `data-pos-ate` (0 a 1)
  para réguas esquemáticas; a montagem escreve `--pos`, `--de` e `--ate` e recusa valor fora da régua.
- Proporção: `<div class="proporcao" data-total="247"><div class="segmento" data-valor="211" data-tom="marca">…</div>
  <div class="segmento" data-valor="36" data-tom="destaque">…</div></div>`; a soma tem de dar `data-total`.
- Barras: `.barras.em-linha` (rótulo à esquerda, barra à direita) e `.rotulos-largos` (coluna de rótulo de 24u, para
  "probabilidade calibrada"); barra de rótulo livre com `data-tom` e `<span class="rotulo-barra">`, nunca com etiqueta
  de fila quando a série não é uma fila (Q25: faixa intermediária da nota final).
- `.etiquetas.em-linha` põe as etiquetas lado a lado; `.lateral.compacta` encurta o espaço entre blocos da coluna lateral.

**Fluxo, caminho e cargas.**
- `<ol class="legenda-fluxo">` numerada (`li.fora` para o que fica fora do caminho); `<p class="caminho
  legenda-caminho">` com um `<span data-passo>` por passo (Q44).
- `.cabeca-fluxo`: frase que abre o fluxo com contagens ("Na vigilância, o ASR enviou:").
- `.cargas-grupos` (Q29): dois `.grupo-carga` ("orçamento fixo", "meta fixa", em `.cabeca-grupo`) numa grade de quatro
  colunas iguais; cada `.carga[data-carga][data-fila]` traz o rótulo da carga, o valor com unidade e a fila vencedora
  nomeada; `.legenda-cargas` diz "melhor das quatro filas". Sem ▲ e sem as marcas de quatro tracinhos.

**Selo.** `<p class="ressalva selo"><span class="rotulo-selo">Condições</span> <span class="cond" data-cond="x">…</span>
· …</p>`: todos os selos levam o rótulo. A montagem troca o " · " entre fichas por `<span class="sep" aria-hidden="true">`,
oculto pela CSS: as fichas ficam separadas por espaço e nenhuma linha termina num ponto pendurado (o texto do fragmento
não muda). Acrescenta `.selo-longo` (letra 1,75u) quando o texto passa de 150 caracteres. No máximo duas fichas quando as
âncoras permitem (Q20, Q29, Q35, Q45, Q49); o resto vai ao aprofundamento do selo. O contorno fino é só das condições:
`.cond` no corpo vira superfície lisa (`.corpo .cond`), e a ficha dentro de `.ressalva` (selo de cartão) mantém o contorno.

**Rodapé e canto.** O glossário do rodapé nunca é cortado (sem `line-clamp`; itens com largura pelo conteúdo). O quadro
tem 2,45u de margem inferior e o canto fica a 0,55u da borda, abaixo da última linha do rodapé.

**Cor do ASR.** `--cor-asr` (#7A4E9C) é um tom próprio do deck novo, distinto de F3 (#D55E00) e do falso positivo
(`--cor-alerta`). Barras, nós de fluxo e pontos de ASR das figuras (por `data-serie="ASR"`) usam o token; o gerador e o
deck antigo não mudam.

**Aberturas.** `<p class="objetivo">` em 2,4u, largura do corpo, no máximo duas linhas, sem encolher (`flex: none`); os
cinco objetivos cabem inteiros. O mapa das aberturas tem 81u.

**Mapa (passada final).** Chamadas do modo `contraste` em alturas diferentes, cada uma sob o seu nó e com fio curto:
"✓ origem da redução" (ordenação, em `--cor-destaque`) e "✗ não reduziu além da ordenação" (decisão, em `--cor-tinta-2`),
com letra de 24 unidades. O selo 3 fica num colchete sobre a ordenação e a parada. "grey area" e "expected loss" em
itálico. Nós não acesos com texto em `--cor-tinta-2`. viewBox 1010 × 398. Desde a conferência no Edge real, cada chamada
tem duas linhas e fica sob o seu nó, as duas na mesma altura e separadas: "✓ origem / da redução" centrada sob a
ordenação e "✗ não reduziu além / da ordenação" alinhada à direita sob a decisão, a 26 unidades da borda; o fio desce 6
unidades e termina antes do texto; a moldura vai até 328, com respiro abaixo das chamadas, e a faixa da equidade começa
em 338. O teste
`test_passada_final_chamadas_do_mapa_sem_tocar_moldura_fios_nem_uma_na_outra` confere as caixas pela geometria.

**Componentes da passada final.** `.componente-resultado` (componente → resultado em cartão largo, Q14);
`.par-numeros` com `.numeros-lado` (dois números lado a lado, Q23); `.resultado-podio` e `.valor-apoio` (o mesmo esquema
nos dois cartões de Q22); `.ancora.no-texto` (âncora no tamanho do texto, Q18 e Q48) e `.ancora.em-texto` (âncora dentro
do item da lista, Q40); `.caixa-lisa` (região em superfície lisa, Q06); `.realce-por-passo` (o objetivo geral inteiro desde
o passo 1, com o realce avançando, Q07); `.miniatura-com-rotulo` (nome do componente sob a miniatura, Q09, por
`data-rotulo` e CSS); `.regua.rotulada` com `.regua-marca.ponta` (pontas rotuladas, Q24); `.notas-lado` (duas notas lado a
lado, Q17); `.convite` (mapa em modo `linha` com a fila acesa e o convite, Q50).

**Condição de base** (Q18): `.linha-condicao.linha-referencia` separa por um fio a condição que vale para todos os
resultados ("frente à referência operacional").

**Cores em SVG desenhado à mão.** Classes `f-<token>` (preenchimento) e `t-<token>` (traço), como `f-marca`,
`f-destaque`, `f-superficie`, `f-esmaecida`, `f-fundo`, `f-nenhum`, `t-destaque`, `t-esmaecida`, `f-serie`/`t-serie`
(cor da série do contexto); `svg.ilustracao` com `--largura` em u (`.larga` ocupa a largura do contêiner).

## Figuras: variante online do gerador

`render_all(anotacoes=True, variante="online")` (padrão: `variante="padrao"`, saída byte a byte igual à anterior, usada
pelo deck antigo e por `text/slides/figures/`). Mesmos dados, mesmas cores e mesmos números; muda a geometria:

- largura de exibição declarada em `LARGURA_ONLINE_U` (curvas: 56u; incerteza: 88u), repetida em `deck.css`
  (`svg.figura-<nome> { width: calc(var(--u) * N) }`; o teste confere as duas); a letra é
  `fonte_minima_online(nome) + 2` unidades do viewBox de 1000, acima do piso de 1,7u nessa largura (33 nas curvas, 22 na
  incerteza). O deck não sobrescreve a letra do gerador;
- traços mais grossos (curvas 6,5; molduras 2,5) e padrões de traço proporcionais (`TRACO_ONLINE`);
- curvas: viewBox 1000 × 600, título do gerador como legenda do eixo y numa linha; rótulos de ASR em duas linhas, sobre
  regiões vazias (vigilância acima e à esquerda do ponto; confirmação entre a guia da meta e as curvas); anotação
  `meta-23` com as marcas 125 e 501 lidas dos CSVs; nas fusões, a chegada de O3 aos 36 fora do eixo vira nota no canto
  superior esquerdo;
- incerteza: títulos de painel em duas linhas, rótulos de linha "O3 · probabilidade", "F3 · fusão com MACD",
  "F4 · fusão" em cor de texto (o contraste de F3 e F4 não basta para texto), passo de marcas legível e halo no rótulo
  de truncamento;
- legenda interna opcional (`legenda=True`); no deck novo a legenda são as etiquetas de fila em HTML;
- a raiz traz `data-variante="online"` e `data-largura-u`;
- nenhum `<style>` embutido: o vazado da incerteza já vem com `fill="#ffffff"` e o halo do rótulo de truncamento com
  atributos de apresentação; o deck fixa os dois em `--cor-fundo`. O documento montado tem um único `<style>` (T-AUT).

Atributos para o deck: `data-serie` (O1 a O4, F3, F4, ASR) em caminhos, marcadores e rótulos; `data-painel` (9, 23, 36);
`data-anotacao="meta-23"`. A CSS do deck colore por `data-serie` (O2 vira #A86F00 por token) e nunca pinta o marcador
`.vazado` (o vazado é a informação "IC inclui zero").

## Passos e revelação

- Passo `k` mostra tudo com `data-passo` menor ou igual a `k`; o resto fica com `.por-revelar` (`opacity:0; visibility:hidden`,
  o espaço é mantido). O estado final contém todo o texto; voltar de um quadro leva ao estado final do anterior.
- `figure[data-revelar="O1 meta-23|O3|O2 O4|ASR"]`: cada segmento separado por `|` é um passo; os itens do segmento
  (separados por espaço) são valores de `data-serie`, `data-painel` ou `data-anotacao` do SVG do gerador, acumulados.
  Um elemento com `data-serie` dentro de um grupo revelado só aparece quando a sua série aparece (em Q27, a guia da
  meta e a marca 501 entram no passo 1; a marca 125, com O3, no passo 2). Sem esses atributos, a figura aparece inteira.
- Título e selo aparecem no passo 1 e ficam até o fim.

## Aprofundamento

- `<template class="aprofundamento" data-id="Qnn.nome" data-alvo="seletor CSS" [data-reserva="Rnn"]>` com `<h3>` (rótulo
  acessível e título do cartão) e o corpo. O `data-id` começa pelo id do quadro. Em tempo de carga o `deck.js` marca cada
  elemento do alvo com `data-aprofundar`, `role="button"` e `aria-label` (e `tabindex=0` em `?modo=livre`).
  Barras e etiquetas são bons alvos (a linha da curva é fina para clicar).
- Clique ou Enter no alvo abre o cartão (38u, do lado oposto ao alvo); "abrir o detalhe" só aparece se a reserva existir
  e empilha o estado atual. Esc ou Backspace fecham o cartão; sem cartão, desempilham. Os cartões e painéis não
  mostram aviso de tecla (a tecla continua valendo).
- Hover só desenha contorno depois que o ponteiro se mexe (`html[data-ponteiro="ativo"]`, desligado após 3 s) e
  nunca altera `display`, `visibility` nem `opacity`.

## Teclado (igual no deck e no console)

→ ↓ PageDown Espaço Enter: próximo passo ou quadro. ← ↑ PageUp: passo anterior (no primeiro, estado final do quadro anterior).
Shift+→/←: quadro inteiro. Home/End: Q01/último principal. Esc/Backspace: fecha a sobreposição ou volta na pilha.
`g` glossário (termos do quadro primeiro), `i` índice (setas e Enter), `m` mapa clicável, `r##`/`q##` abre reserva/quadro
empilhando, `b` tela neutra, Shift+A liga e desliga animações.
URL: `?modo=livre` (botões e Tab), `?tema=academico` (títulos em Sitka), `?acompanhar=1` (recarrega a cada 4 s mantendo
`#Qnn/passo`; desligado por padrão; é só leitura, como a prévia: não abre o protocolo, não publica `estado` nem `pulso` e não obedece a comandos, para que a recarga não a reanuncie ao console nem a faça seguir os comandos dele), `?verificar=1` (ver acima), `?previa=1` (abaixo).

## Modo de prévia (`?previa=1`), para o console

`defesa_online.html?previa=1#Q27/3` mostra só o quadro e o passo pedidos (passo acima do último vai ao estado final;
sem passo, o primeiro). Na prévia:

- não há controles, cartões nem painéis (`html[data-previa]`), e o cursor não some;
- o teclado não é capturado e cliques não abrem nada (o console decide o que fazer com cliques na sua moldura);
- a animação fica desligada (`data-animacao="desligada"`), e `?acompanhar=1` é ignorado;
- o protocolo não é aberto: a prévia não envia `estado` nem `pulso` e não aceita comandos (não se passa pelo palco);
- a página acompanha as mudanças do hash (`iframe.src = "...?previa=1#Q32/2"` ou `location.hash = "#Q32/2"`) e não
  reescreve o hash; `window.DefesaDeck.previa` é `true`.

Conferido no Chrome e no Edge por `file://`: abre no quadro e passo pedidos, ignora teclas e cliques, acompanha o hash,
leva passo excedente ao estado final e não publica mensagem no `BroadcastChannel("defesa-online")`.

## Mapa-espinha: ids, modos e estados

`espinha.svg` tem `<g id="x" data-etapa="x" class="etapa">` para `orl cdr corte acima preserva prob fila parada decisao
equidade` e a moldura `grey`; selos `obj1` a `obj5` dentro de `cdr`, `prob`, `fila`, `decisao` e `equidade`. Desenho
(revisão de fidelidade de 13/12/2026, `capitulo3.tex:39`, `conclusao.tex:3`): a moldura "pós-processamento abaixo do
corte: grey area, cinco componentes" contém exatamente os cinco componentes da tese (`preserva`, `prob`, `fila`, `parada`,
`decisao`); o CdR (`cdr`, classe `entrada`, selo 1) fica fora dela, à esquerda, como entrada: nó de traço interrompido
(`.no-entrada`), legenda "entrada" (`.rot-entrada`) e ligação própria até a probabilidade (`.liga-entrada`, que passa sob a
preservação do corte); a equidade (`equidade`, selo 5) é uma faixa transversal abaixo da moldura, de borda a borda, sem
contar como componente. O selo 3 fica entre a ordenação e a parada. `<title>` e `<desc>` dizem o mesmo; o teste
`test_fase4_espinha_cinco_componentes_na_moldura_e_cdr_fora` confere pela geometria. Os ids não mudaram. Cada cópia no
documento ganha ids com prefixo (`Q08-fila`; com várias espinhas no mesmo quadro, `data-instancia="l1"` na figura dá
`Q09-l1-fila`); o seletor estável é `[data-etapa="fila"]`. Os modos `linha` e `mini` saem sem texto e com
`aria-hidden="true"` (miniaturas de Q09: `<figure class="mapa miniatura" data-espinha="linha" data-instancia="l3"
data-acesa="fila parada"><!-- ESPINHA --></figure>`). As etapas do processo de origem
(`orl`, `corte`, `acima`) levam também a classe `origem`: blocos cheios em `--cor-marca` com texto branco, e o corte como
pílula clara entre eles; o pós-processamento fica numa região em `--cor-superficie` (a grey area) com nós brancos de
contorno firme; os selos de objetivo são círculos em `--cor-destaque`. Letra de 22 unidades (1,96u com o mapa a 90u;
1,74u nas aberturas, a 80u). Estados por classe no grupo: `.acesa` (cheia em `--cor-destaque`, texto branco; as demais
recuam para contorno e texto em `--cor-esmaecida`), `.apagada` (tracejada), `.oculta`. Modos por `data-modo` no `<svg>`:
`completo`, `contraste` (rótulos curtos "origem da redução", sob a ordenação, e "não reduziu além da ordenação", sob a
decisão: a tese diz "só apoia a revisão" do LLM, não da política), `linha` (miniatura sem texto, para
tabela e respiro), `fluxo` (caminho aceso nó a nó), `mini`. Destinos do mapa clicável (tecla `m`): `mapa_destinos` em `ordem.yaml`.

## Protocolo entre janelas (`protocolo.js`)

Envelope JSON, igual nos três transportes (`postMessage` pela referência da janela, `BroadcastChannel("defesa-online")`,
`localStorage` chave `defesa-online:msg`):

`{"p":"defesa-online","v":1,"sessao":"<id>","de":"palco"|"apoio","tipo":"ola"|"ola-resp"|"comando"|"estado"|"pulso"|"eco","seq":n,"t":ms,"dados":{}}`

Ações de `comando` (`dados.acao`): `avancar`, `recuar`, `quadro-seguinte`, `quadro-anterior`, `ir` (`quadro`, `passo`, `empilhar`),
`voltar`, `aprofundar` (`id`), `fechar`, `glossario` (`chave`), `indice`, `mapa`, `destacar` (`alvo`), `tela`, `animacao`.
Deduplicação por `sessao` e `seq`. O palco envia `estado` a cada mudança e `pulso` a cada 1.000 ms. O envelope não mudou
nesta fase; a prévia simplesmente não participa dele.

`dados` de `estado`, `pulso` e `ola-resp` (o `snapshot()` do palco): `quadro`, `passo`, `passos`, `sobreposicao`,
`pilha`, `destaque`, `tela`, `animacao` e, acrescentado na fase 4, `retorno`: `{quadro, passo}` do topo da pilha quando o
palco está numa reserva com origem empilhada (aberta de um quadro, de um aprofundamento com "abrir o detalhe" ou por
`ir` com `empilhar: true` do console), e `null` nos demais casos. É o mesmo destino do botão "← voltar a Qnn" e de
Esc/Backspace; o console pode mostrar esse retorno em destaque sem calcular a pilha. Nenhum campo foi renomeado.
`window.DefesaDeck.retorno()` devolve o mesmo valor.

Campo `aberto` (acrescentado depois, também sem renomear nada): `null` quando nada está aberto no palco; senão
`{aprofundamento, painel, termo}`, com `aprofundamento` igual ao `data-id` do cartão aberto (`"Q27.o3"`) ou `null`,
`painel` igual a `"glossario"`, `"indice"` ou `"mapa"` (ou `null` quando o aberto é um aprofundamento) e `termo` igual à
chave do glossário em foco (ou `null`). Exemplo: `{"aprofundamento": "Q27.o3", "painel": null, "termo": null}`. É o
mesmo que `sobreposicao`, em forma direta para o console marcar os seus botões; `window.DefesaDeck.aberto()` devolve o
mesmo valor.

**Fechar e alternar.** Com um aprofundamento, o glossário, o índice ou o mapa aberto, um clique fora do cartão ou do
painel (em qualquer ponto do palco ou do fundo; no índice e no mapa, que ocupam o palco inteiro, o fundo do painel fora dos itens e dos títulos conta como fora) só fecha: não avança passo, não abre outro aprofundamento e não aciona
controle. Tudo o que abre algo alterna: o mesmo alvo de aprofundamento, o mesmo termo do glossário, as teclas `g`, `i`
e `m`, os botões de índice, glossário e mapa e o mesmo comando do protocolo (`aprofundar` com o mesmo `id`, `glossario`
com a mesma `chave` ou sem chave, `indice`, `mapa`) fecham o que já está aberto. Esc e Backspace continuam fechando.
Duplo clique: um clique de ponteiro que chega menos de 350 ms depois de um clique que abriu, fechou ou alternou uma
sobreposição (aprofundamento, glossário, índice, mapa), ou que acionou o retorno da reserva, é ignorado, sem ação e sem
propagar; assim o duplo clique não abre e fecha na hora. Dois cliques separados por mais de 350 ms continuam alternando;
teclado e comandos do protocolo não passam por esse filtro.

## Uso no dia

Deck em tela cheia num monitor (Edge, F11) e console em outra janela no segundo monitor. A navegação manual em cada
janela funciona sempre: o palco registra o teclado diretamente (`document` escuta `keydown`) e o `protocolo.js` é
criado dentro de `try`; se os transportes falharem, cada janela continua navegável por conta própria e o id no canto do
palco serve para conferir se as duas estão no mesmo quadro. A sincronização automática é um acréscimo. Com `file://`,
o comando `ir` por `BroadcastChannel` entre duas abas funcionou no Chrome e no Edge; `postMessage` por `window.open` e
`localStorage` ficam para a F9.

## Esquema das notas (F7; fora desta fatia)

Notas em `notas/banca.yaml`, `I.yaml` a `IV.yaml`, `reservas.yaml`, `perguntas.yaml`, `gerais.yaml`; campos por quadro:
`origem`, `bloco`, `tempo_s`, `passos[{topicos, lembretes, apontar}]`, `transicao`, `ressalva_completa`, `fontes`, `reservas`,
`aprofundamentos[{id, rotulo, tecla, reserva}]`, `perguntas`. Os `aprofundamentos[].id` têm de existir como `data-id` no quadro.

## Discrepâncias e decisões registradas

1. **III.2 com 190 s, não 200.** Q21 a Q25 somam 10+45+45+25+65 = 190 s; só com 190 o total fecha em 2.400 s. `ordem.yaml` usa 190
   (o teste `test_est_tempos_por_bloco_e_total` confere).
2. **Chaves do glossário.** O glossário de `defesa.html` não tem "revisor perfeito simulado" (a chave é "revisor perfeito"),
   nem "v3 e v3.1" (é "política v3 e v3.1"), e "par verdadeiro e não par" é uma entrada só; "passo" e "PASSO" são a mesma chave.
   `ordem.yaml` usa as chaves existentes.
3. **Mapa a 90u (80u nas aberturas), não 84u nem 70%.** Com letra de 22 unidades no viewBox de 1010, 80u é o mínimo que
   respeita o piso (1,74u).
4. **Letra das figuras.** Resolvida pela variante online do gerador (seção "Figuras"); `?verificar=1` não acusa letra
   abaixo do piso em nenhum dos seis quadros.
5. **Miniatura do mapa no cabeçalho** (seção 2.4, item 6, do projeto) trocada pelo indicador de progresso: no tamanho
   do canto (16u) os nós não tinham texto legível.
6. **Q27, ordem dos passos.** A guia da meta de 23 e a marca de 501 entram com O1 no passo 1 (um número em destaque por
   passo: 501 no passo 1, 125 no passo 2); a ficha as punha no passo 2. A linha do desempate de O1 ficou no aprofundamento
   de O1 (D3). "Na recuperação integral a ordem se inverte." fica sob a figura, no passo 4.
7. **Q01** traz "Universidade Federal do Rio de Janeiro", "Instituto de Estudos em Saúde Coletiva" e "Programa de
   Pós-Graduação em Saúde Coletiva" (folha de rosto, `tese.tex`) no lugar de "IESC-UFRJ".
8. **Q32** (origem S17) junta, no passo 2, a taxa e a linha "subestimado se..." num só parágrafo de apoio; por isso
   declara `excecao_numeros` (seis números visíveis no passo 2, três novos por passo).
