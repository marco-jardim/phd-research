/* apoio.js: console de apoio da autora (vistas Ao vivo e Arguição, cronômetro, prévias, comandos ao palco, busca, impressão).
   Dados: JSON embutido (#dados-apoio), gerado dos YAML de notas por scripts/montar_apoio_online.py.
   O console funciona sozinho; a ligação com a janela do deck (protocolo.js) é um acréscimo e o estado dela fica sempre visível. */
(function () {
  'use strict';
  const P = window.DefesaProtocolo;
  const D = JSON.parse(document.getElementById('dados-apoio').textContent);
  const raiz = document.documentElement;
  const params = new URLSearchParams(location.search);
  const $ = (id) => document.getElementById(id);

  /* ---------------------------------------------------------------- utilidades */
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function fmt(s) {   // texto das notas: *itálico* e `código`
    return esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*([^*]+)\*/g, '<em>$1</em>');
  }
  function normChar(c) { const n = c.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase(); return n ? n[0] : c; }
  function norm(s) { let o = ''; for (let i = 0; i < s.length; i++) o += normChar(s[i]); return o; }
  function mmss(seg) { seg = Math.max(0, Math.round(seg)); return Math.floor(seg / 60) + ':' + String(seg % 60).padStart(2, '0'); }
  function pad2(n) { return String(n).padStart(2, '0'); }
  function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; }
  function limpar(e) { while (e.firstChild) e.removeChild(e.firstChild); return e; }

  /* ---------------------------------------------------------------- dados */
  const ordemIds = D.ordem.map((o) => o.id);
  const infoOrdem = {}; D.ordem.forEach((o) => { infoOrdem[o.id] = o; });
  const inicioQ = {}; let soma = 0; D.ordem.forEach((o) => { inicioQ[o.id] = soma; soma += o.tempo_s; });
  const TOTAL_S = D.total_s || soma;
  const LIMITE_S = 40 * 60;
  const banca = {}; D.banca.forEach((b) => { banca[b.chave] = b; });
  const reservaIds = D.reservas_ordem.map((r) => r.id);
  const ehReserva = (id) => id && id[0] === 'R';
  const existe = (id) => !!id && (ehReserva(id) ? !!D.reservas[id] : !!D.quadros[id]);
  const vistos = {};   // passos informados pelo palco

  function deckConhece(id) {   // sem informação do deck na montagem, presume que o palco conhece o quadro
    if (!Object.keys(D.deck).length && !D.deck_reservas.length) return true;
    return ehReserva(id) ? D.deck_reservas.indexOf(id) >= 0 : !!D.deck[id];
  }
  function passosDe(id) {
    if (vistos[id]) return vistos[id];
    if (ehReserva(id)) return Math.max(1, (D.reservas[id].paginas || 1));
    if (D.deck[id]) return D.deck[id].passos;
    return Math.max(1, (D.quadros[id].passos || []).length);
  }
  function tituloDe(id) { return ehReserva(id) ? D.reservas[id].titulo_curto : D.quadros[id].titulo; }
  function tempoDe(id) { return infoOrdem[id] ? infoOrdem[id].tempo_s : 0; }
  function blocoDe(id) { return infoOrdem[id] ? infoOrdem[id].bloco : null; }
  function nomesExam(chaves) {
    if (!chaves || !chaves.length) return 'qualquer membro';
    return chaves.map((c) => (banca[c] ? banca[c].curto : c)).join(', ');
  }

  /* ---------------------------------------------------------------- estado */
  const est = { quadro: ordemIds[0], passo: 1, pilha: [], vista: 'vivo' };
  let ultimoPrincipal = { quadro: ordemIds[0], passo: 1 };
  let espiando = false;
  let navegou = false;
  let ultimoEnvio = 0;
  const local = { aberto: null, destaque: null, tela: 'normal' };   // o que o console acha que está aberto; o estado publicado pelo deck prevalece
  const sinc = { congelado: null, janela: null, ultimoPulso: 0, palco: null, visto: { pm: 0, bc: 0, ls: 0 }, ecoPalco: {}, sessao: null, comandos: 0, tPalco: 0 };
  const cron = { rodando: false, acum: 0, ultimo: Date.now(), dwell: {}, reserva: 0, zerarEm: 0 };
  let canal = null;
  try {
    canal = P.criar({ de: 'apoio', aoReceber: aoReceber });
  } catch (e) { canal = null; }

  /* ---------------------------------------------------------------- protocolo */
  function cmd(acao, dados) {
    if (!canal || espiando) return false;
    ultimoEnvio = Date.now();
    sinc.comandos++;
    canal.enviar('comando', Object.assign({ acao: acao }, dados || {}));
    if (!viva() && ['aprofundar', 'glossario', 'indice', 'mapa', 'tela', 'destacar'].indexOf(acao) >= 0) avisoManual();
    return true;
  }
  let tAvisoManual = 0;
  function avisoManual() { const t = Date.now(); if (t - tAvisoManual > 8000) { tAvisoManual = t; msg('sem ligação: pedido enviado; os botões só marcam com o deck ligado; confira no deck'); } }
  function semComando() { msg(espiando ? 'espiando: o palco não é comandado' : 'sem ligação com o palco: aja na janela do deck'); }
  function abertoDe(s) {   // campo aberto do deck; sem ele, deriva de sobreposicao
    if (s.aberto !== undefined) return s.aberto;
    const so = s.sobreposicao; if (!so) return null;
    return { aprofundamento: so.tipo === 'aprofundamento' ? so.id : null, painel: so.tipo === 'aprofundamento' ? null : so.tipo, termo: so.tipo === 'glossario' ? (so.id || null) : null };
  }
  function abertoAgora() { return local.aberto; }
  function palcoLigado() { return viva() && !espiando && sinc.palco ? sinc.palco : null; }   // o estado publicado pelo deck; sem ligação, nenhum botão do palco marca
  function abertoPalco() { const p = palcoLigado(); return p && p.aberto !== undefined ? (p.aberto || null) : null; }   // sem o campo aberto, nada marca
  const ultimaAlternancia = { chave: '', t: 0 };
  function repeticao(chave) {   // duplo clique acidental: a mesma alternância em menos de 350 ms é ignorada
    const t = Date.now();
    if (ultimaAlternancia.chave === chave && t - ultimaAlternancia.t < 350) return true;
    ultimaAlternancia.chave = chave; ultimaAlternancia.t = t; return false;
  }
  function viva() { return sinc.ultimoPulso > 0 && Date.now() - sinc.ultimoPulso < 2500; }
  function aoReceber(msg, transporte) {
    if (msg.de !== 'palco') return;
    if (msg.tipo === 'eco') { sinc.ecoPalco[(msg.dados && msg.dados.transporte) || transporte] = Date.now(); return; }
    if (['pulso', 'estado', 'ola-resp'].indexOf(msg.tipo) < 0) return;
    if (transporte === 'pm') sinc.sessao = msg.sessao;                         // a janela aberta por este console é a autoridade
    else if (sinc.sessao && sinc.sessao !== msg.sessao && Date.now() - sinc.ultimoPulso < 5000) return;
    const estavaViva = viva();
    sinc.ultimoPulso = Date.now();
    sinc.sessao = sinc.sessao || msg.sessao;
    adotar(msg, estavaViva);
  }
  function adotar(msg) {
    const s = msg.dados || {};
    if (msg.t < sinc.tPalco) return;   // mensagem atrasada de outro transporte: vale o estado mais novo do deck
    sinc.tPalco = msg.t;
    sinc.palco = s;
    if (msg.t >= ultimoEnvio) { local.aberto = abertoDe(s); local.destaque = s.destaque || null; local.tela = s.tela || 'normal'; }   // o que o deck publica (depois do último comando) prevalece
    if (s.quadro && s.passos) vistos[s.quadro] = s.passos;
    if (sinc.congelado && (s.quadro !== sinc.congelado.quadro || s.passo !== sinc.congelado.passo)) sinc.congelado = null;   // o palco se moveu: volta a seguir
    if (!espiando && !sinc.congelado && msg.t >= ultimoEnvio && s.quadro && existe(s.quadro)) {
      est.quadro = s.quadro;
      est.passo = Math.min(Math.max(1, s.passo || 1), passosDe(s.quadro));
      est.pilha = (s.pilha || []).filter((x) => existe(x.quadro)).map((x) => ({ quadro: x.quadro, passo: x.passo }));
      if (!ehReserva(est.quadro)) ultimoPrincipal = { quadro: est.quadro, passo: est.passo };
    }
    renderNavSePreciso();
    renderSinc();
  }
  // sonda por transporte, independente da deduplicação do protocolo: mostra quais canais chegam de fato
  function sonda(msg, tr) { try { if (P.valido(msg) && msg.de === 'palco') sinc.visto[tr] = Date.now(); } catch (e) { /* ignora */ } }
  window.addEventListener('message', (ev) => { if (sinc.janela && ev.source === sinc.janela) sonda(ev.data, 'pm'); });
  try { if (typeof BroadcastChannel === 'function') { const bc2 = new BroadcastChannel(P.PREFIXO); bc2.onmessage = (ev) => sonda(ev.data, 'bc'); } } catch (e) { /* ignora */ }
  window.addEventListener('storage', (ev) => { if (ev.key === P.PREFIXO + ':msg' && ev.newValue) { try { sonda(JSON.parse(ev.newValue), 'ls'); } catch (e) { /* ignora */ } } });

  function enviarIr(quadro, passo, empilhar) {
    if (!cmd('ir', { quadro: quadro, passo: passo, empilhar: !!empilhar })) return;
    setTimeout(() => {   // uma repetição se o palco não confirmou (mensagem perdida)
      if (!viva() || espiando) return;
      const p = sinc.palco;
      if (p && est.quadro === quadro && est.passo === passo && (p.quadro !== quadro || p.passo !== passo)) cmd('ir', { quadro: quadro, passo: passo, empilhar: false });
    }, 900);
  }
  function abrirPalco() {
    const base = D.deck_url + '#' + est.quadro + (passosDe(est.quadro) > 1 ? '/' + est.passo : '');
    if (sinc.janela && !sinc.janela.closed) { try { sinc.janela.focus(); } catch (e) { /* ignora */ } msg('janela da apresentação já aberta'); return; }
    let w = null;
    try { w = window.open(base, 'defesa-palco', 'popup,width=1280,height=720'); } catch (e) { w = null; }
    if (!w) { msg('o navegador bloqueou a janela; permita pop-ups para este arquivo'); return; }
    sinc.janela = w;
    if (canal) canal.registrarJanela(w);
    [400, 1200, 2500, 4500].forEach((t) => setTimeout(() => { if (canal && !viva()) { canal.enviar('ola', {}); canal.enviar('eco', {}); } }, t));
    msg('janela da apresentação aberta; clique no console para devolver o foco ao teclado');
  }
  setInterval(() => { if (canal && !viva()) { canal.enviar('ola', {}); canal.enviar('eco', {}); } }, 3000);

  /* ---------------------------------------------------------------- navegação */
  function clampPasso(id, p) { const n = passosDe(id); if (p === 'final') return n; return Math.min(Math.max(1, parseInt(p || 1, 10) || 1), n); }
  function mudar(id, passo, opc) {
    opc = opc || {};
    if (!existe(id)) { msg('não há quadro nem reserva ' + id); return false; }
    if (opc.empilhar) est.pilha.push({ quadro: est.quadro, passo: est.passo });
    if (opc.limparPilha) est.pilha = [];
    est.quadro = id; est.passo = clampPasso(id, passo);
    if (!ehReserva(id)) ultimoPrincipal = { quadro: id, passo: est.passo };
    navegou = true;
    renderNav();
    if (opc.enviar !== false) {
      if (deckConhece(id)) { sinc.congelado = null; enviarIr(id, est.passo, !!opc.empilhar); local.aberto = null; local.destaque = null; }
      else if (viva() && sinc.palco) { sinc.congelado = { quadro: sinc.palco.quadro, passo: sinc.palco.passo }; renderSinc(); }   // o deck ainda não tem este quadro: o palco fica onde está
    }
    return true;
  }
  function indiceAtual() { return ordemIds.indexOf(est.quadro); }
  function avancar() {
    const n = passosDe(est.quadro);
    if (est.passo < n) { mudar(est.quadro, est.passo + 1); return; }
    if (ehReserva(est.quadro)) { msg('fim da reserva: Esc ou Backspace voltam'); return; }
    const i = indiceAtual();
    if (i >= 0 && i < ordemIds.length - 1) mudar(ordemIds[i + 1], 1);
    else { setVista('arguicao'); msg('fim da apresentação: vista Arguição'); }
  }
  function recuar() {
    if (est.passo > 1) { mudar(est.quadro, est.passo - 1); return; }
    if (ehReserva(est.quadro)) return;
    const i = indiceAtual();
    if (i > 0) mudar(ordemIds[i - 1], 'final');
  }
  function quadroSeguinte() { if (ehReserva(est.quadro)) return; const i = indiceAtual(); if (i >= 0 && i < ordemIds.length - 1) mudar(ordemIds[i + 1], 'final'); }
  function quadroAnterior() { if (ehReserva(est.quadro)) return; const i = indiceAtual(); if (i > 0) mudar(ordemIds[i - 1], 'final'); }
  function inicio() { mudar(ordemIds[0], 1, { limparPilha: true }); }
  function fim() { mudar(ordemIds[ordemIds.length - 1], 'final', { limparPilha: true }); }
  function voltar(forcar) {   // Esc e Backspace fecham primeiro o que está aberto; o botão de retorno fecha e volta
    if (fecharSobre()) return;
    if (!forcar && abertoAgora()) { if (cmd('fechar')) { local.aberto = null; local.destaque = null; renderMarcas(); } return; }
    if (!est.pilha.length) { if (!cmd('fechar')) msg('nada para voltar'); local.aberto = null; renderMarcas(); return; }
    const s = est.pilha.pop();
    est.quadro = s.quadro; est.passo = clampPasso(s.quadro, s.passo);
    if (!ehReserva(est.quadro)) ultimoPrincipal = { quadro: est.quadro, passo: est.passo };
    renderNav();
    if ((sinc.palco && sinc.palco.sobreposicao) || abertoAgora()) cmd('fechar');
    local.aberto = null; local.destaque = null;
    if (cmd('voltar')) {
      const alvo = { quadro: est.quadro, passo: est.passo };
      setTimeout(() => {
        const p = sinc.palco;
        if (viva() && !espiando && p && est.quadro === alvo.quadro && est.passo === alvo.passo && (p.quadro !== alvo.quadro || p.passo !== alvo.passo)) cmd('ir', { quadro: alvo.quadro, passo: alvo.passo, empilhar: false });
      }, 900);
    }
  }
  function abrirReserva(rid) { if (repeticao('reserva:' + rid)) return; if (est.quadro === rid) { voltar(true); return; } mudar(rid, 1, { empilhar: true }); }   // alterna: com a reserva aberta, volta à origem
  function analisarSalto(txt) {
    const m = /^\s*([qr])?\s*(\d{1,2})(?:\s*[\/\s]\s*(\d{1,2}))?\s*$/i.exec(txt || '');
    if (!m) return null;
    const letra = (m[1] || 'q').toUpperCase();
    return { id: letra + pad2(parseInt(m[2], 10)), passo: m[3] ? parseInt(m[3], 10) : 1 };
  }
  function saltar(txt) {
    const a = analisarSalto(txt);
    if (!a) { msg('use Q27, R08 ou Q27/3'); return false; }
    if (!existe(a.id)) { msg(a.id + ' não existe nas notas'); return false; }
    setVista('vivo');
    return mudar(a.id, a.passo, { empilhar: a.id !== est.quadro });
  }

  /* ---------------------------------------------------------------- mensagens */
  let tMsg = 0;
  function msg(txt) {
    const e = $('msg'); e.textContent = txt;
    clearTimeout(tMsg); tMsg = setTimeout(() => { e.textContent = ''; }, 5000);
  }

  /* ---------------------------------------------------------------- prévias */
  function previa(box, id, passo, rotuloVazio) {
    const fr = box.querySelector('iframe');
    const noDeck = !!id && (ehReserva(id) ? D.deck_reservas.indexOf(id) >= 0 : !!D.deck[id]);
    box.classList.toggle('vazio', !noDeck);
    box.querySelector('.previa-vazia-id').textContent = id || '';
    box.querySelector('.previa-vazia-txt').textContent = id ? (rotuloVazio || 'ainda não existe no deck') : 'fim da apresentação';
    if (!noDeck) return;
    const hash = '#' + id + (passosDe(id) > 1 ? '/' + passo : '');
    const url = D.deck_url + '?previa=1' + hash;
    if (box.dataset.url !== url) { box.dataset.url = url; fr.src = url; }
  }

  /* ---------------------------------------------------------------- render: navegação e conteúdo do quadro */
  let chaveNav = '';
  function chaveAtual() { return [est.quadro, est.passo, passosDe(est.quadro), est.pilha.map((x) => x.quadro + '/' + x.passo).join(','), espiando ? 1 : 0].join('|'); }
  function renderNavSePreciso() { if (chaveAtual() !== chaveNav) renderNav(); }

  function proximoDe() {
    const id = est.quadro; const n = passosDe(id);
    if (ehReserva(id)) {
      if (est.passo < n) return { id: id, passo: est.passo + 1, rotulo: 'próxima página' };
      const s = est.pilha[est.pilha.length - 1];
      return s ? { id: s.quadro, passo: s.passo, rotulo: 'volta para' } : null;
    }
    if (est.passo < n) return { id: id, passo: est.passo + 1, rotulo: 'próximo passo' };
    const i = indiceAtual();
    return i >= 0 && i < ordemIds.length - 1 ? { id: ordemIds[i + 1], passo: 1, rotulo: 'próximo quadro' } : null;
  }
  function depoisDe(prox) {
    if (ehReserva(est.quadro)) return null;
    let i = indiceAtual();
    if (i < 0) return null;
    if (prox && prox.id !== est.quadro) i += 1;   // o próximo já é outro quadro
    const j = i + 1;
    return j < ordemIds.length ? ordemIds[j] : null;
  }

  function renderNav() {
    chaveNav = chaveAtual();
    const id = est.quadro; const res = ehReserva(id); const n = passosDe(id);
    raiz.dataset.quadroAtual = id;
    $('id-grande').textContent = id;
    $('passo-txt').textContent = (res ? 'reserva, página ' : 'passo ') + est.passo + ' de ' + n;
    $('titulo-txt').innerHTML = fmt(tituloDe(id));
    $('titulo-txt').title = tituloDe(id).replace(/\*/g, '');
    const o = infoOrdem[id];
    $('bloco-txt').textContent = res ? 'reserva (fora dos 40 min)' : ((D.blocos[o.bloco] ? D.blocos[o.bloco].rotulo : o.bloco) + ' · previsto ' + mmss(o.tempo_s) + (o.tipo === 'abertura' ? ' · abertura' : ''));
    $('atual-id').textContent = id + (n > 1 ? ' · ' + est.passo + '/' + n : '');
    const pr = proximoDe();
    previa($('previa-atual'), id, est.passo);
    previa($('previa-prox'), pr ? pr.id : null, pr ? pr.passo : 1);
    $('prox-id').textContent = pr ? (pr.rotulo + ': ' + pr.id + (passosDe(pr.id) > 1 ? ' · ' + pr.passo + '/' + passosDe(pr.id) : '')) : 'fim';
    const dep = depoisDe(pr);
    $('depois-txt').innerHTML = dep ? '<strong>' + dep + '</strong> ' + fmt(tituloDe(dep)) + ' <span class="rotulo-meta">' + mmss(tempoDe(dep)) + '</span>' : '<span class="vazio-txt">nada depois; a Arguição abre ao avançar</span>';
    renderFala(); renderApoio();
    $('rot-aprof').textContent = res ? 'ABRE DE' : 'APROFUNDAMENTOS';
    $('reservas-ligadas').closest('.cartao').hidden = false;
    renderBolinhas(); renderRetorno();
    renderTempo(); renderSinc();
    renderMarcas();
    save();
  }

  function renderBolinhas() {
    const box = limpar($('bolinhas')); const n = passosDe(est.quadro);
    box.hidden = n < 2;
    for (let i = 1; i <= n; i++) {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'bolinha' + (i === est.passo ? ' atual' : (i < est.passo ? ' visto' : ''));
      b.setAttribute('aria-label', (ehReserva(est.quadro) ? 'página ' : 'passo ') + i + ' de ' + n); if (i === est.passo) b.setAttribute('aria-current', 'step'); b.tabIndex = -1;
      b.addEventListener('click', () => mudar(est.quadro, i));
      box.appendChild(b);
    }
  }
  function retornoAtual() {   // o mesmo destino do botão do palco: campo retorno do estado, ou o topo da pilha local
    if (!ehReserva(est.quadro)) return null;
    if (viva() && !espiando && sinc.palco && sinc.palco.retorno && existe(sinc.palco.retorno.quadro)) return sinc.palco.retorno;
    return est.pilha[est.pilha.length - 1] || null;
  }
  function renderRetorno() {
    const b = $('b-retorno'); const r = retornoAtual();
    b.hidden = !r;
    if (r) b.textContent = '← voltar a ' + r.quadro + (passosDe(r.quadro) > 1 ? ' · passo ' + r.passo : '');
  }
  function renderPonte() {   // pontes de vocabulário: termo da tese ↔ termo da literatura da banca, para dizer em voz alta
    const box = $('ponte'); const lista = limpar($('ponte-lista'));
    const q = ehReserva(est.quadro) ? null : D.quadros[est.quadro];
    const itens = ((q && q.ponte_vocabulario) || []).filter((p) => !p.passo || p.passo === est.passo);
    box.hidden = !itens.length;
    itens.forEach((p) => {
      const quem = (p.quem || []).map((c) => (banca[c] ? banca[c].curto : c)).join(', ');
      const li = el('li', null, '<span class="ponte-termos">' + fmt(p.termo_da_tese) + ' ↔ ' + fmt(p.termo_da_banca) + '</span>' + (quem ? '<span class="ponte-quem">(' + esc(quem) + ')</span>' : '') + '<span class="ponte-frase">' + fmt(p.frase) + '</span>');
      if (p.base_nota) li.title = p.base_nota;
      lista.appendChild(li);
    });
  }
  /* ---- painel Dizer: abertura (passo 1), fala do passo, transição (último passo) e prévia do próximo passo ---- */
  const posLeitura = {}; let chaveLeitura = '';
  function tokensNumericos(lista) {
    const t = []; (lista || []).forEach((s) => (String(s).match(/\d[\d.,]*\d%?|\d%?/g) || []).forEach((m) => { if (t.indexOf(m) < 0) t.push(m); }));
    return t;
  }
  function realcarNumeros(html, tokens) {   // os números a dizer aparecem realçados dentro do texto
    if (!tokens.length) return html;
    return html.split(/(<[^>]*>)/).map((parte) => (parte[0] === '<' ? parte : parte.replace(/\d[\d.,]*\d%?|\d%?/g, (m) => (tokens.indexOf(m) >= 0 ? '<span class="n-dito">' + m + '</span>' : m)))).join('');
  }
  function frases(alvo, lista, toks, cls) { (lista || []).forEach((s) => alvo.appendChild(el('p', 'dz-frase' + (cls ? ' ' + cls : ''), realcarNumeros(fmt(s), toks)))); }
  function atualizarLembrete() {   // lembrete de abertura das notas gerais: antes de começar e no primeiro quadro
    const box = $('lembrete-abertura'); const la = D.gerais && D.gerais.lembrete_abertura;
    if (!box || !la || !la.texto) return;
    if (!box.firstChild) {
      box.appendChild(document.createTextNode(la.texto + ' '));
      if (/^https:\/\//.test(la.link || '')) { const a = el('a', 'lembrete-link'); a.href = la.link; a.target = '_blank'; a.rel = 'noopener'; a.textContent = la.link; box.appendChild(a); }
    }
    const mostrar = est.quadro === ordemIds[0] || (!cron.rodando && !cron.acum);
    if (box.hidden === mostrar) box.hidden = !mostrar;
  }
  function renderFala() {
    renderPonte(); atualizarLembrete();
    const id = est.quadro; const res = ehReserva(id);
    const ab = $('dz-abertura'); const fl = limpar($('dz-fala-txt')); const tr = $('dz-transicao'); const px = $('dz-proximo');
    limpar($('dz-abertura-txt')); limpar($('dz-transicao-txt')); limpar($('dz-proximo-txt'));
    limpar($('numero-falado')); limpar($('nao-ler')); limpar($('lembretes')); limpar($('apontar'));
    const pk = $('palavras-chave');
    if (res) {
      const r = D.reservas[id];
      $('fala-passo').textContent = id; $('fala-meta').textContent = 'resposta';
      ab.hidden = true; tr.hidden = true; px.hidden = true; pk.hidden = true;
      fl.classList.add('longo');
      fl.appendChild(el('p', 'dz-frase dz-pergunta', fmt(r.pergunta)));
      fl.appendChild(el('p', 'dz-frase', fmt(r.resposta)));
      $('numero-falado').appendChild(el('span', 'vazio-txt', 'a resposta da reserva acima'));
      $('nao-ler').appendChild(el('li', null, 'tabelas e números da reserva ficam na tela'));
      $('lembretes').appendChild(el('li', null, 'Esc ou Backspace voltam ao quadro de origem'));
      ajustarExtras();
      chaveLeitura = id + '/' + est.passo; $('dizer-rolagem').scrollTop = posLeitura[chaveLeitura] || 0;
      return;
    }
    fl.classList.remove('longo');
    const q = D.quadros[id]; const ps = q.passos || []; const n = passosDe(id);
    const pa = ps[Math.min(est.passo, ps.length) - 1] || { fala: [] };
    const toks = tokensNumericos(q.numero_falado);
    $('fala-passo').textContent = 'passo ' + est.passo + '/' + n;
    $('fala-meta').textContent = (q.meta_palavras ? q.meta_palavras + ' palavras · ' : '') + mmss(q.tempo_s);
    pk.hidden = !pa.palavras_chave; pk.textContent = pa.palavras_chave ? 'palavras-chave: ' + pa.palavras_chave : '';
    ab.hidden = !(est.passo === 1 && q.abertura);
    if (!ab.hidden) frases($('dz-abertura-txt'), [q.abertura], toks);
    frases(fl, pa.fala, toks);
    if (!(pa.fala || []).length) fl.appendChild(el('p', 'dz-frase vazio-txt', 'sem fala nas notas'));
    const ultimo = est.passo >= n;
    tr.hidden = !(ultimo && q.transicao);
    if (!tr.hidden) frases($('dz-transicao-txt'), [q.transicao], toks);
    // prévia de leitura: o próximo passo ou, no último, a abertura do próximo quadro
    let rotuloPx = ''; let txtPx = [];
    if (!ultimo) { const nx = ps[Math.min(est.passo + 1, ps.length) - 1]; rotuloPx = 'Próximo passo'; txtPx = ((nx && nx.fala) || []).slice(0, 2); }
    else { const i = indiceAtual(); const prox = i >= 0 && i < ordemIds.length - 1 ? ordemIds[i + 1] : null; if (prox && D.quadros[prox].abertura) { rotuloPx = 'Próximo quadro ' + prox; txtPx = [D.quadros[prox].abertura]; } }
    px.hidden = !txtPx.length; $('dz-proximo-rotulo').textContent = rotuloPx; frases($('dz-proximo-txt'), txtPx, []);
    const nf = q.numero_falado || [];
    if (nf.length) nf.forEach((t) => $('numero-falado').appendChild(el('span', t.length > 14 ? 'num longo' : 'num', fmt(t)))); else $('numero-falado').appendChild(el('span', 'vazio-txt', 'nenhum número a dizer'));
    const nl = q.nao_ler || [];
    if (nl.length) nl.forEach((t) => $('nao-ler').appendChild(el('li', null, fmt(t)))); else $('nao-ler').appendChild(el('li', null, '<span class="vazio-txt">nada a evitar</span>'));
    const lem = pa.lembretes || []; const apt = (pa.apontar || []).filter((x, k, arr) => arr.indexOf(x) === k);
    if (lem.length) lem.forEach((t) => $('lembretes').appendChild(el('li', null, fmt(t)))); else $('lembretes').appendChild(el('li', null, '<span class="vazio-txt">sem lembretes neste passo</span>'));
    const rot = {}; (q.aprofundamentos || []).forEach((a) => { rot[a.id] = a.rotulo; });
    apt.forEach((a) => {
      const b = el('button', 'botao botao-peq botao-apontar', 'apontar: ' + fmt(rot[a] || a.replace(/^Q\d+\./, '')));
      b.type = 'button'; b.dataset.alvo = a; b.setAttribute('aria-pressed', palcoLigado() && palcoLigado().destaque === a ? 'true' : 'false');
      b.addEventListener('click', () => apontar(a));
      $('apontar').appendChild(b);
    });
    ajustarExtras();
    chaveLeitura = id + '/' + est.passo; $('dizer-rolagem').scrollTop = posLeitura[chaveLeitura] || 0;   // posição de leitura preservada ao voltar
  }
  function apontar(alvo) {   // alterna: o segundo clique apaga o anel
    if (repeticao('destacar:' + alvo)) return;
    const ja = local.destaque === alvo;
    if (!cmd('destacar', { alvo: ja ? null : alvo })) { semComando(); return; }
    local.destaque = ja ? null : alvo; renderMarcas();
  }
  function alternarAprof(id) {   // o mesmo botão ou a mesma tecla fecha; outro id troca (o deck substitui o cartão)
    if (repeticao('aprofundar:' + id)) return;
    const ab = abertoAgora(); const ja = !!ab && ab.aprofundamento === id;
    if (!cmd('aprofundar', { id: id })) { semComando(); return; }
    local.aberto = ja ? null : { aprofundamento: id, painel: null, termo: null }; renderMarcas();
  }
  function alternarPainel(nome) {   // glossario, indice ou mapa do palco
    if (repeticao('painel:' + nome)) return;
    const ab = abertoAgora(); const ja = !!ab && ab.painel === nome;
    if (!cmd(nome, nome === 'glossario' ? { chave: null } : {})) { semComando(); return; }
    local.aberto = ja ? null : { aprofundamento: null, painel: nome, termo: null }; renderMarcas();
  }
  function alternarTela() {
    if (repeticao('tela')) return;
    if (!cmd('tela')) { semComando(); return; }
    local.tela = local.tela === 'neutra' ? 'normal' : 'neutra'; renderMarcas();
  }

  function botaoReserva(rid, extra) {
    const li = el('li');
    const b = el('button', 'btn-acao reserva', '<span class="idr">' + rid + '</span><span class="tx">' + fmt(D.reservas[rid].titulo_curto) + (extra ? ' <span class="rotulo-meta">' + esc(extra) + '</span>' : '') + '</span>');
    b.type = 'button'; b.dataset.reserva = rid; b.setAttribute('aria-pressed', 'false');
    b.addEventListener('click', () => abrirReserva(rid));
    li.appendChild(b); return li;
  }
  function renderApoio() {
    const id = est.quadro; const res = ehReserva(id);
    const aprof = limpar($('aprofundamentos')); const rl = limpar($('reservas-ligadas'));
    const ressalvas = limpar($('ressalvas')); const perg = limpar($('perguntas'));
    const termos = limpar($('termos')); const fontes = limpar($('fontes'));
    const pi = $('pilha-info');
    let pids = []; let termosL = []; let fontesL = []; let rs = [];
    if (res) {
      const r = D.reservas[id];
      (r.abrir_de || []).forEach((q) => {
        const li = el('li'); const bb = el('button', 'btn-acao', '<span class="idr">' + q + '</span><span class="tx">' + fmt(D.quadros[q].titulo) + '</span>');
        bb.type = 'button'; bb.addEventListener('click', () => { mudar(q, 1, { empilhar: false }); }); li.appendChild(bb); aprof.appendChild(li);
      });
      const orig = retornoAtual(); const ids = ((orig && D.quadros[orig.quadro]) ? (D.quadros[orig.quadro].reservas || []) : []).slice();   // as reservas ligadas ao quadro de origem, com a aberta marcada
      if (ids.indexOf(id) < 0) ids.unshift(id);
      ids.forEach((rid) => { if (D.reservas[rid]) rl.appendChild(botaoReserva(rid)); });
      $('rot-reservas').textContent = orig ? 'RESERVAS LIGADAS A ' + orig.quadro : 'RESERVA ABERTA';
      pids = r.perguntas || []; termosL = r.termos_lembrete || []; fontesL = r.fontes || [];
      ressalvas.appendChild(el('p', null, fmt(r.ressalva_completa || 'sem ressalva própria')));
    } else {
      const q = D.quadros[id];
      $('rot-reservas').textContent = 'RESERVAS LIGADAS';
      (q.aprofundamentos || []).forEach((a) => {
        const li = el('li');
        const b = el('button', 'btn-acao', '<kbd>' + (a.tecla || '') + '</kbd><span class="tx">' + fmt(a.rotulo) + '</span>');
        b.type = 'button'; b.dataset.aprof = a.id; b.setAttribute('aria-pressed', 'false');
        b.addEventListener('click', () => alternarAprof(a.id));
        li.appendChild(b);
        if (a.reserva && D.reservas[a.reserva]) { const br = el('button', 'btn-reserva-peq', a.reserva); br.type = 'button'; br.dataset.reserva = a.reserva; br.setAttribute('aria-pressed', 'false'); br.title = 'abrir ' + a.reserva + ' no palco; de novo, volta'; br.addEventListener('click', () => abrirReserva(a.reserva)); li.appendChild(br); }
        aprof.appendChild(li);
      });
      (q.atalhos_console || []).forEach((a) => {
        const li = el('li');
        const b = el('button', 'btn-acao', '<kbd>console</kbd><span class="tx">' + fmt(a.rotulo) + '</span>');
        b.type = 'button';
        b.addEventListener('click', () => { if (a.pergunta) abrirPergunta(a.pergunta); else if (a.reserva) abrirReserva(a.reserva); });
        li.appendChild(b);
        if (a.reserva && D.reservas[a.reserva]) { const br = el('button', 'btn-reserva-peq', a.reserva); br.type = 'button'; br.dataset.reserva = a.reserva; br.setAttribute('aria-pressed', 'false'); br.addEventListener('click', () => abrirReserva(a.reserva)); li.appendChild(br); }
        if (a.pergunta && D.perguntas[a.pergunta]) { const bp = el('button', 'btn-reserva-peq', a.pergunta); bp.type = 'button'; bp.addEventListener('click', () => abrirPergunta(a.pergunta)); li.appendChild(bp); }
        aprof.appendChild(li);
      });
      if (!aprof.children.length) aprof.appendChild(el('li', null, '<span class="vazio-txt">nenhum aprofundamento neste quadro</span>'));
      rs = q.reservas || [];
      rs.forEach((rid) => rl.appendChild(botaoReserva(rid)));
      if (!rs.length) rl.appendChild(el('li', null, '<span class="vazio-txt">nenhuma reserva ligada</span>'));
      pids = q.perguntas || []; termosL = q.termos || []; fontesL = q.fontes || [];
      const rc = q.ressalva_completa ? '<p>' + fmt(q.ressalva_completa) + '</p>' : '';
      const rx = q.ressalva_complemento ? '<p><b>acrescenta a nota:</b> ' + fmt(q.ressalva_complemento) + '</p>' : '';
      ressalvas.innerHTML = rc + rx || '<p class="vazio-txt">sem ressalva própria</p>';
    }
    pi.hidden = true;   // a pilha não é mostrada: na reserva, o botão de retorno do topo diz para onde se volta
    const validas = pids.filter((pid) => D.perguntas[pid]);
    $('perguntas-n').textContent = validas.length ? '(' + validas.length + ')' : '';
    validas.forEach((pid) => perg.appendChild(cartaoPergunta(pid)));
    if (perg.firstElementChild) { perg.firstElementChild.open = true; perg.firstElementChild.classList.add('ativa'); }   // a primeira resposta já vem aberta
    $('card-perguntas').hidden = !validas.length;
    $('vivo').classList.toggle('sem-perguntas', !validas.length);   // sem perguntas, o espaço volta para os tópicos
    aplicarPainelPerguntas();
    $('ressalvas-resumo').textContent = resumo(res ? D.reservas[id].ressalva_completa : (D.quadros[id].ressalva_completa || ''));
    $('fontes-resumo').textContent = fontesL.length + (fontesL.length === 1 ? ' fonte' : ' fontes');
    $('termos-n').textContent = termosL.length ? termosL.length + (termosL.length === 1 ? ' termo' : ' termos') : 'nenhum';
    if (!termosL.length) termos.appendChild(el('p', 'vazio-txt', 'nenhum termo novo'));
    termosL.forEach((t) => termos.appendChild(el('p', 'termo-item', '<b>' + fmt(t.termo) + '</b>: ' + fmt(t.definicao))));
    if (fontesL.length) { const ul = el('ul'); fontesL.forEach((f) => ul.appendChild(el('li', null, fmt(f)))); fontes.appendChild(ul); } else fontes.appendChild(el('p', 'vazio-txt', 'sem fontes registradas'));
  }

  let extrasAbertos = true; let extrasManual = false;   // a fala tem prioridade: números e lembretes recolhem sozinhos quando ela não cabe (tecla d fixa a escolha)
  function aplicarExtras() {
    $('fala-extras').hidden = !extrasAbertos;
    $('b-extras').setAttribute('aria-pressed', extrasAbertos ? 'true' : 'false');
    $('extras-dica').textContent = extrasAbertos ? '' : '(d)';
  }
  function alternarExtras() { extrasManual = true; extrasAbertos = !extrasAbertos; aplicarExtras(); }
  function ajustarExtras() {   // sem escolha manual, mostra números e lembretes só se a fala couber no painel
    if (extrasManual) return;
    extrasAbertos = true; aplicarExtras();
    const r = $('dizer-rolagem');
    if (r.scrollHeight > r.clientHeight + 2) { extrasAbertos = false; aplicarExtras(); }
  }
  let perguntasAbertas = window.innerHeight >= 900;   // em telas baixas (1366x768) o painel fica a uma tecla (p)
  function resumo(s) { const x = String(s || '').replace(/[*`]/g, ''); return x ? (x.length > 120 ? x.slice(0, 117) + '…' : x) : 'sem ressalva própria'; }
  function aplicarPainelPerguntas() {
    $('card-perguntas').classList.toggle('fechado', !perguntasAbertas);
    $('perguntas-dica').textContent = perguntasAbertas ? '' : 'p abre';   // o atalho só aparece quando o painel está recolhido
    $('b-perguntas').setAttribute('aria-expanded', perguntasAbertas ? 'true' : 'false');
  }
  function alternarPerguntas(v) { perguntasAbertas = typeof v === 'boolean' ? v : !perguntasAbertas; aplicarPainelPerguntas(); }
  function proximaPergunta(delta) {
    const ds = Array.from($('perguntas').querySelectorAll('details.pergunta'));
    if (!ds.length) { msg('este quadro não tem perguntas ligadas; v abre a Arguição'); return; }
    const i = ds.findIndex((d) => d.open);
    const novo = i < 0 ? 0 : (i + delta + ds.length) % ds.length;
    ds.forEach((d, k) => { d.open = k === novo; d.classList.toggle('ativa', k === novo); });
    alternarPerguntas(true); ds[novo].scrollIntoView({ block: 'nearest' });
  }
  function cartaoPergunta(pid, tokens) {
    const p = D.perguntas[pid];
    const d = el('details', 'pergunta'); d.id = 'p-' + pid;
    const marca = p.base === 'fonte' ? '<span class="chip fonte" title="' + esc(p.base_nota || '') + '">fonte</span>' : '<span class="chip inferencia" title="' + esc(p.base_nota || '') + '">inferência</span>';
    const sem = p.estado === 'sem_cobertura_na_tese' ? ' <span class="chip semcob">sem cobertura na tese</span>' : '';
    const sum = el('summary', null, '<span class="chip id">' + pid + '</span><span class="chip exam">' + esc(nomesExam(p.examinadores)) + '</span>' + marca + sem + ' <span>' + realce(fmt(p.pergunta), tokens) + '</span>');
    d.appendChild(sum);
    const c = el('div', 'corpo', '<p>' + realce(fmt(p.resposta), tokens) + '</p>');
    if (p.base_nota) c.appendChild(el('p', 'vazio-txt', 'base: ' + esc(p.base) + ' · ' + esc(p.base_nota)));
    const ac = el('div', 'acoes');
    (p.reservas || []).forEach((rid) => { if (!D.reservas[rid]) return; const b = el('button', 'botao botao-peq', 'abrir ' + rid + ' no palco'); b.type = 'button'; b.dataset.reserva = rid; b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => abrirReserva(rid)); ac.appendChild(b); });
    if (tokens !== undefined) (p.quadros || []).forEach((qid) => { const b = el('button', 'botao botao-peq', 'ir a ' + qid); b.type = 'button'; b.addEventListener('click', () => { setVista('vivo'); mudar(qid, 1, { empilhar: true }); }); ac.appendChild(b); });
    if (ac.children.length) c.appendChild(ac);
    d.appendChild(c);
    return d;
  }
  function abrirPergunta(pid) {   // alterna: o segundo clique no mesmo botão recolhe a pergunta
    if (repeticao('pergunta:' + pid)) return;
    const d = $('p-' + pid);
    if (!d) { msg(pid + ' não está entre as perguntas deste quadro; a Arguição (v) a mostra'); return; }
    if (d.open && perguntasAbertas) { d.open = false; return; }
    alternarPerguntas(true); d.open = true; d.scrollIntoView({ block: 'nearest' });
  }

  /* ---------------------------------------------------------------- realce de busca */
  function realce(html, tokens) {
    if (!tokens || !tokens.length) return html;
    return html.split(/(<[^>]*>)/).map((parte) => {
      if (parte[0] === '<') return parte;
      const n = norm(parte); const marcas = new Array(parte.length).fill(false);
      tokens.forEach((tk) => { let i = n.indexOf(tk); while (i >= 0) { for (let k = i; k < i + tk.length; k++) marcas[k] = true; i = n.indexOf(tk, i + 1); } });
      let o = ''; let dentro = false;
      for (let k = 0; k < parte.length; k++) {
        if (marcas[k] && !dentro) { o += '<mark>'; dentro = true; }
        if (!marcas[k] && dentro) { o += '</mark>'; dentro = false; }
        o += parte[k];
      }
      return o + (dentro ? '</mark>' : '');
    }).join('');
  }

  /* ---------------------------------------------------------------- relógio e tempo */
  function ctxPrincipal() { return ehReserva(est.quadro) ? ultimoPrincipal.quadro : est.quadro; }
  function dwellBloco(b) { let s = 0; D.ordem.forEach((o) => { if (o.bloco === b) s += (cron.dwell[o.id] || 0); }); return s / 1000; }
  function renderTempo() {
    const d = new Date();
    $('hora').textContent = pad2(d.getHours()) + ':' + pad2(d.getMinutes());
    const tot = cron.acum / 1000; const ctx = ctxPrincipal(); const o = infoOrdem[ctx];
    $('cron-total').textContent = mmss(tot); $('cron-limite').textContent = mmss(LIMITE_S);
    const ini = inicioQ[ctx]; const fimQ = ini + o.tempo_s;
    let nivel; let txt;
    if (cron.acum === 0 && !cron.rodando) { nivel = 'parado'; txt = 'parado: t inicia'; }
    else {
      if (tot < ini - 10) { nivel = 'adiantado'; txt = 'adiantada ' + mmss(ini - tot); }
      else if (tot > fimQ + 10) { nivel = tot > fimQ + 90 ? 'critico' : 'atrasado'; txt = 'atrasada ' + mmss(tot - fimQ); }
      else { nivel = 'ok'; txt = 'no ritmo'; }
      if (!cron.rodando) txt = 'pausado · ' + txt;
    }
    const ce = $('cron-estado'); ce.dataset.nivel = nivel; ce.textContent = txt;
    const bt = $('barra-total'); bt.style.width = Math.min(100, tot / LIMITE_S * 100) + '%';
    bt.dataset.nivel = tot >= 39 * 60 ? 'critico' : tot >= 35 * 60 ? 'atrasado' : '';
    $('barra-total-marca').style.left = (ini / LIMITE_S * 100) + '%';
    // aviso de 35:00 e 39:00
    const av = $('aviso-tempo');
    if (tot >= LIMITE_S) { av.hidden = false; av.dataset.nivel = 'critico'; av.textContent = 'TEMPO ESGOTADO: +' + mmss(tot - LIMITE_S) + ' além dos 40:00'; }
    else if (tot >= 39 * 60) { av.hidden = false; av.dataset.nivel = 'critico'; av.textContent = 'ATENÇÃO 39:00: faltam ' + mmss(LIMITE_S - tot) + ', concluir'; }
    else if (tot >= 35 * 60) { av.hidden = false; av.dataset.nivel = 'atencao'; av.textContent = 'ATENÇÃO 35:00: faltam ' + mmss(LIMITE_S - tot); }
    else av.hidden = true;
    $('topo').dataset.nivel = av.hidden ? '' : av.dataset.nivel;
    // bloco
    const b = o.bloco; const prevB = (D.blocos[b] && D.blocos[b].tempo_s) || 0; const gB = dwellBloco(b);
    $('bloco-rotulo').textContent = 'bloco ' + b; $('bloco-gasto').textContent = mmss(gB); $('bloco-previsto').textContent = mmss(prevB);
    const be = $('bloco-estado'); const barB = $('barra-bloco');
    if (gB > prevB) { const ex = gB - prevB; be.dataset.nivel = ex > 60 ? 'critico' : 'atrasado'; be.textContent = 'estourou +' + mmss(ex); }
    else { be.dataset.nivel = 'ok'; be.textContent = 'restam ' + mmss(prevB - gB); }
    barB.style.width = Math.min(100, prevB ? gB / prevB * 100 : 0) + '%'; barB.dataset.nivel = gB > prevB ? (gB - prevB > 60 ? 'critico' : 'atrasado') : '';
    // quadro
    const gQ = (cron.dwell[ctx] || 0) / 1000; const pQ = o.tempo_s;
    $('quadro-gasto').textContent = mmss(gQ); $('quadro-previsto').textContent = mmss(pQ);
    const qe = $('quadro-estado'); const barQ = $('barra-quadro');
    if (ehReserva(est.quadro)) { qe.dataset.nivel = 'parado'; qe.textContent = 'em reserva: ' + mmss(cron.reserva / 1000); }
    else if (gQ > pQ) { const ex = gQ - pQ; qe.dataset.nivel = ex > 30 ? 'critico' : 'atrasado'; qe.textContent = 'passou +' + mmss(ex); }
    else { qe.dataset.nivel = 'ok'; qe.textContent = 'restam ' + mmss(pQ - gQ); }
    barQ.style.width = Math.min(100, pQ ? gQ / pQ * 100 : 0) + '%'; barQ.dataset.nivel = gQ > pQ ? (gQ - pQ > 30 ? 'critico' : 'atrasado') : '';
    const marcas = $('barra-quadro-marcas'); const n = passosDe(ctx);
    if (marcas.dataset.n !== ctx + ':' + n) { marcas.dataset.n = ctx + ':' + n; limpar(marcas); for (let i = 1; i < n; i++) { const t = document.createElement('i'); t.style.left = (i / n * 100) + '%'; marcas.appendChild(t); } }
    const bc = $('b-cron'); bc.textContent = cron.rodando ? 'pausar cronômetro' : (cron.acum ? 'retomar cronômetro' : 'iniciar cronômetro');
    bc.setAttribute('aria-pressed', cron.rodando ? 'true' : 'false');
  }
  let nTick = 0;
  function tick() {
    atualizarLembrete();
    const agora = Date.now(); const dt = Math.min(Math.max(0, agora - cron.ultimo), 2000); cron.ultimo = agora;
    if (cron.rodando) {
      cron.acum += dt;
      if (ehReserva(est.quadro)) cron.reserva += dt;
      else cron.dwell[est.quadro] = (cron.dwell[est.quadro] || 0) + dt;
    }
    renderTempo(); renderSinc();
    if (++nTick % 8 === 0) save();
  }
  function alternarCron() { cron.ultimo = Date.now(); cron.rodando = !cron.rodando; renderTempo(); save(); msg(cron.rodando ? 'cronômetro em marcha' : 'cronômetro pausado'); }
  function zerarCron() {
    const agora = Date.now();
    if (agora - cron.zerarEm > 3000) { cron.zerarEm = agora; msg('clique em "zerar" de novo em 3 s para zerar o cronômetro'); return; }
    cron.acum = 0; cron.dwell = {}; cron.reserva = 0; cron.rodando = false; cron.zerarEm = 0; cron.ultimo = agora; renderTempo(); save(); msg('cronômetro zerado');
  }

  /* ---------------------------------------------------------------- sincronização na tela */
  function renderSinc() {
    const ligada = viva(); const agora = Date.now();
    renderRetorno();
    const s = $('sinc');
    s.classList.toggle('ligado', ligada); s.classList.toggle('manual', !ligada);
    $('sinc-ponto').textContent = ligada ? '●' : '○';
    $('sinc-rotulo').textContent = ligada ? 'sincronizado' : 'manual';
    const tr = ['pm', 'bc', 'ls'].filter((k) => agora - sinc.visto[k] < 2500);
    $('sinc-detalhe').textContent = ligada ? (tr.length ? 'canais: ' + tr.join(' · ') : 'canal: protocolo') : 'sem ligação: navegue o deck à mão';
    const pi = $('palco-info'); const p = sinc.palco;
    if (ligada && p) {
      const partes = ['palco em ' + p.quadro + (p.passos > 1 ? ' passo ' + p.passo + '/' + p.passos : '')];
      if (espiando && (p.quadro !== est.quadro || p.passo !== est.passo)) partes.unshift('ESPIANDO');
      if (p.sobreposicao) partes.push(p.sobreposicao.tipo + (p.sobreposicao.id ? ' ' + p.sobreposicao.id : '') + ' aberto');
      if (sinc.congelado) partes.push('o deck ainda não tem ' + est.quadro + ': o palco fica parado');
      if (p.tela === 'neutra') partes.push('tela neutra');
      if (p.destaque) partes.push('apontando ' + p.destaque);
      pi.hidden = false; pi.textContent = partes.join(' · ');
    } else { pi.hidden = !espiando; pi.textContent = espiando ? 'ESPIANDO: o palco não é comandado' : ''; }
    renderMarcas();
  }
  /* estado dos botões do palco: só o publicado pelo deck (aberto, destaque, tela, quadro); sem ligação, nenhum marca. Os do console seguem o próprio console */
  function renderMarcas() {
    const pal = palcoLigado(); const ab = abertoPalco() || {}; const confirmado = !!pal;
    const marca = (e, on, deck) => {
      if (!e) return;
      e.setAttribute('aria-pressed', on ? 'true' : 'false');
      e.classList.toggle('ativo', !!on);
      if (on && deck && !confirmado) e.dataset.pedido = '1'; else delete e.dataset.pedido;
    };
    document.querySelectorAll('[data-aprof]').forEach((b) => marca(b, ab.aprofundamento === b.dataset.aprof, true));
    document.querySelectorAll('[data-alvo]').forEach((b) => marca(b, !!pal && pal.destaque === b.dataset.alvo, true));
    document.querySelectorAll('[data-reserva]').forEach((b) => marca(b, !!pal && pal.quadro === b.dataset.reserva, true));
    marca($('b-glossario'), ab.painel === 'glossario', true); marca($('b-indice-palco'), ab.painel === 'indice', true); marca($('b-mapa'), ab.painel === 'mapa', true);
    marca($('b-neutra'), !!pal && pal.tela === 'neutra', true);
    marca($('b-indice'), !$('sobre-indice').hidden, false); marca($('b-ajuda'), !$('sobre-ajuda').hidden, false);
    marca($('b-vista'), est.vista === 'arguicao', false); marca($('b-tema'), raiz.dataset.tema === 'claro', false); marca($('b-espiar'), espiando, false);
  }
  function alternarEspiar() {
    espiando = !espiando;
    if (!espiando && sinc.palco && viva() && existe(sinc.palco.quadro)) { est.quadro = sinc.palco.quadro; est.passo = clampPasso(est.quadro, sinc.palco.passo); est.pilha = (sinc.palco.pilha || []).map((x) => ({ quadro: x.quadro, passo: x.passo })); }
    renderNav(); msg(espiando ? 'espiando: navegue sem mexer no palco; "." volta ao palco' : 'de volta ao palco');
  }

  /* ---------------------------------------------------------------- vistas, sobreposições */
  function setVista(v) {
    est.vista = v; raiz.dataset.vista = v;
    $('vivo').hidden = v !== 'vivo'; $('arguicao').hidden = v !== 'arguicao';
    $('b-vista').textContent = v === 'vivo' ? 'vista: Arguição' : 'vista: Ao vivo'; renderMarcas();
    if (v === 'arguicao') { renderArguicao(); setTimeout(() => { const b = $('busca'); if (b) b.focus(); }, 0); }
    else if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
    save();
  }
  function fecharSobre() {
    let fechou = false;
    ['sobre-indice', 'sobre-ajuda'].forEach((i) => { if (!$(i).hidden) { $(i).hidden = true; fechou = true; } });
    if (fechou) renderMarcas();
    return fechou;
  }
  function abrirIndice() {
    const lista = limpar($('indice-lista'));
    const porBloco = {}; D.ordem.forEach((o) => { (porBloco[o.bloco] = porBloco[o.bloco] || []).push(o); });
    Object.keys(porBloco).forEach((b) => {
      const sec = el('div', 'indice-bloco'); sec.appendChild(el('h3', null, esc((D.blocos[b] ? D.blocos[b].rotulo : b)) + ' · ' + mmss(D.blocos[b] ? D.blocos[b].tempo_s : 0)));
      porBloco[b].forEach((o) => sec.appendChild(itemIndice(o.id, D.quadros[o.id].titulo, mmss(o.tempo_s))));
      lista.appendChild(sec);
    });
    const sr = el('div', 'indice-bloco'); sr.appendChild(el('h3', null, 'RESERVAS (abrem empilhando)'));
    D.reservas_ordem.forEach((r) => sr.appendChild(itemIndice(r.id, r.titulo_curto, r.paginas + ' p.')));
    lista.appendChild(sr);
    $('sobre-ajuda').hidden = true; $('sobre-indice').hidden = false; renderMarcas();
    const at = lista.querySelector('[aria-current="true"]') || lista.querySelector('button'); if (at) { at.focus(); at.scrollIntoView({ block: 'center' }); }
  }
  function itemIndice(id, titulo, t) {
    const b = el('button', 'indice-item', '<span class="i-id">' + id + '</span><span class="i-tx">' + fmt(titulo) + '</span><span class="i-t">' + esc(t) + '</span>');
    b.type = 'button'; b.dataset.ir = id; b.setAttribute('aria-current', id === est.quadro ? 'true' : 'false');
    b.addEventListener('click', () => { $('sobre-indice').hidden = true; setVista('vivo'); mudar(id, 1, { empilhar: ehReserva(id) && id !== est.quadro }); });
    return b;
  }
  function abrirAjuda() {
    const linhas = [
      ['Navegação', ['<kbd>→</kbd> <kbd>↓</kbd> <kbd>PgDn</kbd> <kbd>Espaço</kbd> <kbd>Enter</kbd> próximo passo ou quadro', '<kbd>←</kbd> <kbd>↑</kbd> <kbd>PgUp</kbd> passo anterior', '<kbd>Shift</kbd>+<kbd>→</kbd>/<kbd>←</kbd> quadro inteiro', '<kbd>Home</kbd> / <kbd>End</kbd> Q01 / Q50', '<kbd>q</kbd>+dois dígitos: quadro; <kbd>r</kbd>+dois dígitos: reserva (empilha)', '<kbd>j</kbd> ou <kbd>/</kbd> campo para saltar (Q27, R08, Q27/3)', '<kbd>Esc</kbd> <kbd>Backspace</kbd> voltar na pilha, fechar cartão']],
      ['Comandos ao palco', ['<kbd>1</kbd> a <kbd>9</kbd> aprofundamento do quadro', '<kbd>g</kbd> glossário · <kbd>m</kbd> mapa · <kbd>b</kbd> tela neutra · <kbd>Shift</kbd>+<kbd>A</kbd> animações', 'botões "apontar" desenham o anel de destaque no deck (segundo clique apaga)']],
      ['Console', ['<kbd>v</kbd> vista Ao vivo / Arguição · <kbd>i</kbd> índice · <kbd>l</kbd> tema claro/escuro', '<kbd>t</kbd> cronômetro (zerar: botão, duas vezes)', '<kbd>p</kbd> mostra ou esconde as perguntas · <kbd>n</kbd>/<kbd>N</kbd> próxima/anterior resposta · <kbd>c</kbd> condições · <kbd>f</kbd> fontes · <kbd>x</kbd> termos', '<kbd>.</kbd> espiar: navegar sem mexer no palco', '<kbd>Ctrl</kbd>+<kbd>P</kbd> imprime as notas por quadro (plano C)']],
      ['Estado da ligação', ['SINCRONIZADO: o console recebe o pulso do deck (1 por segundo) e os dois se movem juntos', 'MANUAL: sem ligação; o console navega sozinho e o deck se navega à mão', 'canais: pm = postMessage; bc = BroadcastChannel; ls = localStorage']]
    ];
    const c = limpar($('ajuda-corpo'));
    if (D.gerais && D.gerais.uso_no_dia) linhas.push(['Uso no dia', D.gerais.uso_no_dia.map((x) => esc(x))]);
    linhas.forEach((g) => { c.appendChild(el('h3', null, g[0])); g[1].forEach((l) => c.appendChild(el('p', null, l))); });
    $('sobre-indice').hidden = true; $('sobre-ajuda').hidden = false; renderMarcas();
  }

  /* ---------------------------------------------------------------- Arguição */
  const filtro = { exam: null, tipo: 'todos' };
  function dadosBusca() {
    const itens = [];
    Object.keys(D.perguntas).sort().forEach((pid) => {
      const p = D.perguntas[pid];
      const nomes = (p.examinadores || []).map((c) => (banca[c] ? banca[c].nome : c)).join(' ');
      itens.push({ tipo: 'pergunta', id: pid, titulo: p.pergunta, corpo: p.resposta, extra: [pid, nomes, (p.reservas || []).join(' '), (p.quadros || []).join(' ')].join(' '), exam: p.examinadores || [] });
    });
    reservaIds.forEach((rid) => {
      const r = D.reservas[rid];
      itens.push({ tipo: 'reserva', id: rid, titulo: r.titulo_curto + ' ' + r.pergunta, corpo: r.resposta, extra: [rid, (r.abrir_de || []).join(' ')].join(' '), exam: [] });
    });
    const vistosT = {};
    Object.keys(D.quadros).forEach((qid) => (D.quadros[qid].termos || []).forEach((t) => {
      if (vistosT[t.termo]) { vistosT[t.termo].extra += ' ' + qid; return; }
      vistosT[t.termo] = { tipo: 'termo', id: t.termo, titulo: t.termo, corpo: t.definicao, extra: qid, exam: [] };
      itens.push(vistosT[t.termo]);
    }));
    itens.forEach((i) => { i.nt = norm(i.titulo); i.nc = norm(i.corpo); i.ne = norm(i.extra); });
    return itens;
  }
  let ITENS = null;
  function renderArguicao() {
    if (!ITENS) ITENS = dadosBusca();
    // chips de examinador e de tipo
    const fe = limpar($('filtro-exam'));
    [{ chave: null, rotulo: 'todos' }].concat(D.banca.map((b) => ({ chave: b.chave, rotulo: b.curto }))).forEach((x) => {
      const b = el('button', 'botao', esc(x.rotulo)); b.type = 'button'; b.setAttribute('aria-pressed', filtro.exam === x.chave ? 'true' : 'false');
      b.addEventListener('click', () => { filtro.exam = x.chave; renderArguicao(); }); fe.appendChild(b);
    });
    const ft = limpar($('filtro-tipo'));
    [['todos', 'tudo'], ['pergunta', 'perguntas'], ['reserva', 'reservas'], ['termo', 'termos']].forEach((x) => {
      const b = el('button', 'botao', x[1]); b.type = 'button'; b.setAttribute('aria-pressed', filtro.tipo === x[0] ? 'true' : 'false');
      b.addEventListener('click', () => { filtro.tipo = x[0]; renderArguicao(); }); ft.appendChild(b);
    });
    const g = limpar($('arg-reservas-grade'));
    D.reservas_ordem.forEach((r) => {
      const b = el('button', null, '<b>' + r.id + '</b>' + fmt(r.titulo_curto)); b.type = 'button'; b.title = r.titulo_curto;
      b.dataset.reserva = r.id; b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => abrirReserva(r.id)); g.appendChild(b);
    });
    const tokens = norm($('busca').value).split(/\s+/).filter(Boolean);
    const reservasDoExam = {};
    if (filtro.exam) Object.keys(D.perguntas).forEach((pid) => { const p = D.perguntas[pid]; if ((p.examinadores || []).indexOf(filtro.exam) >= 0) (p.reservas || []).forEach((r) => { reservasDoExam[r] = true; }); });
    const res = [];
    ITENS.forEach((i) => {
      if (filtro.tipo !== 'todos' && i.tipo !== filtro.tipo) return;
      if (filtro.exam) { if (i.tipo === 'pergunta') { if (i.exam.indexOf(filtro.exam) < 0) return; } else if (i.tipo === 'reserva') { if (!reservasDoExam[i.id]) return; } else return; }
      let score = 0;
      for (const tk of tokens) {
        const t = i.nt.indexOf(tk) >= 0; const c = i.nc.indexOf(tk) >= 0; const e = i.ne.indexOf(tk) >= 0;
        if (!t && !c && !e) return;
        score += (t ? 3 : 0) + (c ? 1 : 0) + (e ? 2 : 0);
      }
      res.push({ i: i, score: score });
    });
    if (tokens.length) res.sort((a, b) => b.score - a.score);
    const lista = limpar($('arg-lista'));
    $('arg-contagem').textContent = res.length + ' resultado' + (res.length === 1 ? '' : 's') + (tokens.length ? ' para "' + $('busca').value.trim() + '"' : '');
    if (!res.length) lista.appendChild(el('div', 'arg-vazio', 'nada encontrado; tente outra palavra ou limpe os filtros'));
    res.slice(0, 120).forEach((r) => lista.appendChild(cartaoArg(r.i, tokens)));
  }
  function cartaoArg(i, tokens) {
    if (i.tipo === 'pergunta') {
      const p = D.perguntas[i.id]; const c = el('div', 'arg-card'); c.dataset.tipo = 'pergunta'; c.dataset.id = i.id;
      const marca = p.base === 'fonte' ? '<span class="chip fonte" title="' + esc(p.base_nota || '') + '">fonte</span>' : '<span class="chip inferencia" title="' + esc(p.base_nota || '') + '">inferência</span>';
      const sem = p.estado === 'sem_cobertura_na_tese' ? '<span class="chip semcob">sem cobertura na tese</span>' : '';
      c.appendChild(el('h3', null, '<span class="chip id">' + i.id + '</span><span class="chip exam">' + esc(nomesExam(p.examinadores)) + '</span>' + marca + sem + '<span>' + realce(fmt(p.pergunta), tokens) + '</span>'));
      c.appendChild(el('p', 'resp', realce(fmt(p.resposta), tokens)));
      const ac = el('div', 'acoes');
      (p.reservas || []).forEach((rid) => { if (!D.reservas[rid]) return; const b = el('button', 'botao botao-peq', 'abrir ' + rid + ' no palco'); b.type = 'button'; b.dataset.reserva = rid; b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => abrirReserva(rid)); ac.appendChild(b); });
      (p.quadros || []).forEach((qid) => { const b = el('button', 'botao botao-peq', 'ir a ' + qid); b.type = 'button'; b.addEventListener('click', () => { setVista('vivo'); mudar(qid, 1, { empilhar: true }); }); ac.appendChild(b); });
      c.appendChild(ac); return c;
    }
    if (i.tipo === 'reserva') {
      const r = D.reservas[i.id]; const c = el('div', 'arg-card reserva'); c.dataset.tipo = 'reserva'; c.dataset.id = i.id;
      c.appendChild(el('h3', null, '<span class="chip id">' + i.id + '</span><span>' + realce(fmt(r.titulo_curto), tokens) + '</span>'));
      c.appendChild(el('p', 'resp', '<em>' + realce(fmt(r.pergunta), tokens) + '</em>'));
      c.appendChild(el('p', 'resp', realce(fmt(r.resposta), tokens)));
      const ac = el('div', 'acoes'); const b = el('button', 'botao botao-destaque botao-peq', 'abrir ' + i.id + ' no palco'); b.type = 'button'; b.dataset.reserva = i.id; b.setAttribute('aria-pressed', 'false'); b.addEventListener('click', () => abrirReserva(i.id)); ac.appendChild(b);
      (r.abrir_de || []).forEach((qid) => { const bq = el('button', 'botao botao-peq', 'ir a ' + qid); bq.type = 'button'; bq.addEventListener('click', () => { setVista('vivo'); mudar(qid, 1, { empilhar: true }); }); ac.appendChild(bq); });
      c.appendChild(ac); return c;
    }
    const c = el('div', 'arg-card'); c.dataset.tipo = 'termo'; c.dataset.id = i.id;
    c.appendChild(el('h3', null, '<span class="chip">termo</span><span>' + realce(fmt(i.titulo), tokens) + '</span>'));
    c.appendChild(el('p', 'resp', realce(fmt(i.corpo), tokens) + ' <span class="rotulo-meta">quadros: ' + esc(i.extra) + '</span>'));
    return c;
  }

  /* ---------------------------------------------------------------- impressão das notas por quadro */
  function construirImpressao() {
    const raizImp = limpar($('impressao'));
    const barra = el('div', 'imp-barra', '<button type="button" class="botao" id="imp-botao">imprimir (Ctrl+P)</button> Notas por quadro: uma folha por quadro, luz e fonte para papel.');
    raizImp.appendChild(barra);
    D.ordem.forEach((o) => {
      const q = D.quadros[o.id]; const f = el('article', 'nota-folha'); f.dataset.id = o.id;
      f.appendChild(el('div', 'nota-cab', '<span class="nota-id">' + o.id + '</span><span class="nota-titulo">' + fmt(q.titulo) + '</span><span class="nota-meta">' + esc((D.blocos[o.bloco] ? D.blocos[o.bloco].rotulo : o.bloco)) + ' · ' + mmss(o.tempo_s) + (q.meta_palavras ? ' · ~' + q.meta_palavras + ' palavras' : '') + '</span>'));
      if (q.abertura) { f.appendChild(el('h2', null, 'Abertura')); f.appendChild(el('p', 'dizer', fmt(q.abertura))); }
      f.appendChild(el('h2', null, 'Fala, por passo'));
      (q.passos || []).forEach((p, k) => {
        const d = el('div', 'imp-passo', '<b>passo ' + (k + 1) + ' de ' + (q.passos.length) + '</b>');
        (p.fala || []).forEach((s) => d.appendChild(el('p', 'dizer', fmt(s))));
        if (p.palavras_chave) d.appendChild(el('div', 'imp-fonte', 'palavras-chave: ' + fmt(p.palavras_chave)));
        if ((p.lembretes || []).length) { const ul2 = el('ul'); p.lembretes.forEach((t) => ul2.appendChild(el('li', 'lembrar', 'lembrar: ' + fmt(t)))); d.appendChild(ul2); }
        if ((p.apontar || []).length) d.appendChild(el('div', 'imp-fonte', 'apontar: ' + esc(p.apontar.join(', '))));
        f.appendChild(d);
      });
      f.appendChild(el('h2', null, 'Números'));
      f.appendChild(el('div', null, ((q.numero_falado || []).map((t) => '<span class="num">' + fmt(t) + '</span>').join('') || '<span class="imp-fonte">nenhum número a dizer</span>')));
      if ((q.nao_ler || []).length) { const ul = el('ul', 'naoler'); q.nao_ler.forEach((t) => ul.appendChild(el('li', null, 'não ler: ' + fmt(t)))); f.appendChild(ul); }
      if (q.transicao) { f.appendChild(el('h2', null, 'Transição, no último passo')); f.appendChild(el('p', 'dizer', fmt(q.transicao))); }
      f.appendChild(el('h2', null, 'Condições e ressalvas'));
      f.appendChild(el('p', null, fmt(q.ressalva_completa || '') + (q.ressalva_complemento ? ' ' + fmt(q.ressalva_complemento) : '')));
      if ((q.ponte_vocabulario || []).length) {
        f.appendChild(el('h2', null, 'Ponte de vocabulário'));
        q.ponte_vocabulario.forEach((p) => f.appendChild(el('p', 'ponte-imp', '<b>' + fmt(p.termo_da_tese) + ' ↔ ' + fmt(p.termo_da_banca) + '</b> <small>(' + esc((p.quem || []).map((c) => (banca[c] ? banca[c].curto : c)).join(', ')) + (p.passo ? '; passo ' + p.passo : '') + ')</small> ' + fmt(p.frase))));
      }
      if ((q.reservas || []).length) f.appendChild(el('p', null, '<b>Reservas:</b> ' + q.reservas.map((r) => r + ' ' + esc(D.reservas[r].titulo_curto)).join(' · ')));
      if ((q.aprofundamentos || []).length) f.appendChild(el('p', null, '<b>Aprofundamentos:</b> ' + q.aprofundamentos.map((a) => (a.tecla || '') + ' ' + fmt(a.rotulo)).join(' · ')));
      if ((q.perguntas || []).length) {
        f.appendChild(el('h2', null, 'Perguntas prováveis'));
        q.perguntas.forEach((pid) => {
          const p = D.perguntas[pid]; if (!p) return;
          f.appendChild(el('div', 'imp-p', '<b>' + pid + '</b> <small>(' + esc(nomesExam(p.examinadores)) + '; ' + (p.base === 'fonte' ? 'fonte' : 'inferência') + (p.estado === 'sem_cobertura_na_tese' ? '; sem cobertura na tese' : '') + ')</small> ' + fmt(p.pergunta) + '<br>' + fmt(p.resposta)));
        });
      }
      if ((q.fontes || []).length) f.appendChild(el('div', 'imp-fonte', 'Fontes: ' + q.fontes.map(fmt).join(' | ')));
      raizImp.appendChild(f);
    });
    reservaIds.forEach((rid) => {
      const r = D.reservas[rid]; const f = el('article', 'nota-folha imp-reserva'); f.dataset.id = rid;
      f.appendChild(el('div', 'nota-cab', '<span class="nota-id">' + rid + '</span><span class="nota-titulo">' + fmt(r.titulo_curto) + '</span><span class="nota-meta">reserva · ' + r.paginas + ' p. · abre de ' + esc((r.abrir_de || []).join(', ')) + '</span>'));
      f.appendChild(el('p', 'lembrar', fmt(r.pergunta)));
      f.appendChild(el('p', 'dizer', fmt(r.resposta)));
      if (r.ressalva_completa) f.appendChild(el('p', null, '<b>Ressalva:</b> ' + fmt(r.ressalva_completa)));
      if ((r.fontes || []).length) f.appendChild(el('div', 'imp-fonte', r.fontes.map(fmt).join(' | ')));
      raizImp.appendChild(f);
    });
    const b = $('imp-botao'); if (b) b.addEventListener('click', () => window.print());
  }

  /* ---------------------------------------------------------------- persistência leve */
  function save() {
    try { localStorage.setItem('apoio-online:estado', JSON.stringify({ q: est.quadro, p: est.passo, acum: cron.acum, dwell: cron.dwell, reserva: cron.reserva, tema: raiz.dataset.tema, up: ultimoPrincipal, ts: Date.now() })); } catch (e) { /* file:// restrito */ }
  }
  function restaurar() {
    let s = null;
    try { s = JSON.parse(localStorage.getItem('apoio-online:estado') || 'null'); } catch (e) { s = null; }
    if (!s) return;
    if (s.tema === 'claro' || s.tema === 'escuro') raiz.dataset.tema = s.tema;
    if (params.get('zerar') === '1' || !s.ts || Date.now() - s.ts > 15 * 60 * 1000) return;   // só recarga recente (até 15 min) recupera quadro e cronômetro
    if (s.q && existe(s.q)) { est.quadro = s.q; est.passo = clampPasso(s.q, s.p); }
    if (s.up && existe(s.up.quadro)) ultimoPrincipal = s.up;
    cron.acum = s.acum || 0; cron.dwell = s.dwell || {}; cron.reserva = s.reserva || 0;
  }

  /* ---------------------------------------------------------------- teclado e cliques */
  let pendente = null;
  function emCampo(t) { return t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable); }
  function tecla(ev) {
    if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
    const k = ev.key;
    if (emCampo(ev.target)) { if (k === 'Escape') { ev.target.blur(); ev.preventDefault(); } return; }
    if (!$('sobre-indice').hidden) {
      if (k === 'Escape' || k === 'i' || k === 'I') { $('sobre-indice').hidden = true; renderMarcas(); ev.preventDefault(); return; }
      if (['ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft'].indexOf(k) >= 0) {
        const bs = Array.from($('indice-lista').querySelectorAll('button')); let i = bs.indexOf(document.activeElement); if (i < 0) i = 0;
        i = Math.min(Math.max(0, i + ((k === 'ArrowDown' || k === 'ArrowRight') ? 1 : -1)), bs.length - 1); bs[i].focus(); ev.preventDefault();
      }
      return;
    }
    if (!$('sobre-ajuda').hidden) { if (k === 'Escape' || k === '?') { $('sobre-ajuda').hidden = true; renderMarcas(); ev.preventDefault(); } return; }
    if (ev.target && ev.target.closest && ev.target.closest('button, summary, a') && (k === ' ' || k === 'Enter')) return;   // o botão focado trata a tecla
    if (pendente) {
      if (/^\d$/.test(k) && Date.now() - pendente.t < 2500) {
        pendente.d += k; pendente.t = Date.now(); ev.preventDefault();
        if (pendente.d.length === 2) { const id = pendente.l.toUpperCase() + pendente.d; pendente = null; setVista('vivo'); if (ehReserva(id)) abrirReserva(id); else mudar(id, 1, { empilhar: id !== est.quadro }); }   // r + número alterna a reserva como o botão
        return;
      }
      pendente = null;
    }
    if (/^[1-9]$/.test(k)) {
      const q = ehReserva(est.quadro) ? null : D.quadros[est.quadro];
      const a = q && (q.aprofundamentos || []).filter((x) => String(x.tecla) === k)[0];
      if (a) alternarAprof(a.id);
      ev.preventDefault(); return;
    }
    switch (k) {
      case 'ArrowRight': case 'ArrowDown': case 'PageDown': case ' ': case 'Enter':
        if (est.vista !== 'vivo' && k !== 'PageDown') return;
        if (ev.shiftKey && k === 'ArrowRight') quadroSeguinte(); else avancar(); break;
      case 'ArrowLeft': case 'ArrowUp': case 'PageUp':
        if (est.vista !== 'vivo' && k !== 'PageUp') return;
        if (ev.shiftKey && k === 'ArrowLeft') quadroAnterior(); else recuar(); break;
      case 'Home': inicio(); break;
      case 'End': fim(); break;
      case 'Escape': case 'Backspace': voltar(); break;
      case 'v': case 'V': setVista(est.vista === 'vivo' ? 'arguicao' : 'vivo'); break;
      case 'i': abrirIndice(); break;
      case 'I': alternarPainel('indice'); break;
      case '?': abrirAjuda(); break;
      case 'j': case 'J': case '/': if (est.vista === 'arguicao') $('busca').focus(); else $('salto').focus(); break;
      case 't': case 'T': alternarCron(); break;
      case '.': alternarEspiar(); break;
      case 'l': case 'L': alternarTema(); break;
      case 'g': case 'G': alternarPainel('glossario'); break;
      case 'm': case 'M': alternarPainel('mapa'); break;
      case 'b': case 'B': alternarTela(); break;
      case 'A': cmd('animacao'); break;
      case 'p': case 'P': alternarPerguntas(); break;
      case 'd': case 'D': alternarExtras(); break;
      case 'n': proximaPergunta(1); break;
      case 'N': proximaPergunta(-1); break;
      case 'c': case 'C': $('det-ressalvas').open = !$('det-ressalvas').open; break;
      case 'f': case 'F': $('det-fontes').open = !$('det-fontes').open; break;
      case 'x': case 'X': $('det-termos').open = !$('det-termos').open; break;
      case 'q': case 'Q': case 'r': case 'R': pendente = { l: k, d: '', t: Date.now() }; break;
      default: return;
    }
    ev.preventDefault();
  }
  document.addEventListener('keydown', tecla);
  document.addEventListener('click', (ev) => {
    const b = ev.target instanceof Element ? ev.target.closest('button, summary') : null;
    if (b && !b.closest('input') && document.activeElement === b) b.blur();   // o foco volta ao corpo: as setas continuam navegando
  });
  function alternarTema() { raiz.dataset.tema = raiz.dataset.tema === 'claro' ? 'escuro' : 'claro'; $('b-tema').textContent = raiz.dataset.tema === 'claro' ? 'tema escuro' : 'tema claro'; renderMarcas(); save(); }

  /* ---------------------------------------------------------------- ligações dos controles */
  $('b-palco').addEventListener('click', abrirPalco);
  $('b-retorno').addEventListener('click', () => voltar(true));
  $('b-perguntas').addEventListener('click', () => alternarPerguntas());
  $('b-extras').addEventListener('click', alternarExtras);
  $('dizer-rolagem').addEventListener('scroll', () => { if (chaveLeitura) posLeitura[chaveLeitura] = $('dizer-rolagem').scrollTop; });
  $('b-indice').addEventListener('click', () => { if (!$('sobre-indice').hidden) fecharSobre(); else abrirIndice(); });
  $('b-vista').addEventListener('click', () => setVista(est.vista === 'vivo' ? 'arguicao' : 'vivo'));
  $('b-cron').addEventListener('click', alternarCron);
  $('b-zerar').addEventListener('click', zerarCron);
  $('b-espiar').addEventListener('click', alternarEspiar);
  $('b-neutra').addEventListener('click', alternarTela);
  $('b-glossario').addEventListener('click', () => alternarPainel('glossario'));
  $('b-indice-palco').addEventListener('click', () => alternarPainel('indice'));
  $('b-mapa').addEventListener('click', () => alternarPainel('mapa'));
  $('b-tema').addEventListener('click', alternarTema);
  $('b-ajuda').addEventListener('click', () => { if (!$('sobre-ajuda').hidden) fecharSobre(); else abrirAjuda(); });
  $('b-imprimir').addEventListener('click', () => window.print());
  $('arg-voltar').addEventListener('click', () => { setVista('vivo'); const u = ultimoPrincipal; if (est.quadro !== u.quadro || est.passo !== u.passo) mudar(u.quadro, u.passo, { limparPilha: true }); });
  $('salto').addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { if (saltar(ev.target.value)) { ev.target.value = ''; ev.target.blur(); } ev.preventDefault(); } });
  $('busca').addEventListener('input', renderArguicao);
  ['sobre-indice', 'sobre-ajuda'].forEach((i) => $(i).addEventListener('click', (ev) => { if (ev.target === $(i)) { $(i).hidden = true; renderMarcas(); } }));

  /* ---------------------------------------------------------------- partida */
  restaurar();
  if (params.get('tema') === 'claro' || params.get('tema') === 'escuro') raiz.dataset.tema = params.get('tema');
  $('b-tema').textContent = raiz.dataset.tema === 'claro' ? 'tema escuro' : 'tema claro';
  construirImpressao();
  if (params.get('imprimir') === '1') raiz.classList.add('modo-impressao');
  const m0 = /^#(Q\d{2}|R\d{2})(?:\/(\d+))?$/.exec(location.hash);
  if (m0 && existe(m0[1])) { est.quadro = m0[1]; est.passo = clampPasso(m0[1], m0[2] || 1); }
  if (!ehReserva(est.quadro)) ultimoPrincipal = { quadro: est.quadro, passo: est.passo };
  window.addEventListener('hashchange', () => {   // #Q27/3 na barra de endereço também navega
    const m1 = /^#(Q\d{2}|R\d{2})(?:\/(\d+))?$/.exec(location.hash);
    if (m1 && existe(m1[1]) && (m1[1] !== est.quadro || clampPasso(m1[1], m1[2] || 1) !== est.passo)) mudar(m1[1], m1[2] || 1);
  });
  $('cron-limite').textContent = mmss(LIMITE_S);
  setVista(params.get('vista') === 'arguicao' ? 'arguicao' : 'vivo');
  aplicarExtras();
  renderNav();
  cron.ultimo = Date.now();
  setInterval(tick, 250);
  window.addEventListener('beforeunload', save);
  if (canal) { canal.enviar('ola', {}); canal.enviar('eco', {}); }

  window.ApoioConsole = {
    estado: est, dados: D, sinc: sinc, cron: cron,
    ir: mudar, avancar: avancar, recuar: recuar, voltar: voltar, saltar: saltar, abrirReserva: abrirReserva, abrirPalco: abrirPalco,
    passosDe: passosDe, proximoDe: proximoDe, analisarSalto: analisarSalto, realce: realce, norm: norm,
    espiando: () => espiando
  };
})();
