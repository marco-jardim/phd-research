/* deck.js: estado, passos, pilha, aprofundamentos, glossário, índice, mapa, protocolo e ?verificar=1.
   Estado único: {quadro, passo, passos, sobreposicao, pilha, destaque, tela, animacao}. */
(function () {
  'use strict';
  const P = window.DefesaProtocolo;
  const raiz = document.documentElement;
  const params = new URLSearchParams(location.search);
  /* ?previa=1: só o quadro e o passo pedidos pelo hash (#Q27/3), sem controles, sem teclado, sem animação e
     sem protocolo; acompanha as mudanças do hash. Para a prévia do console (iframe ou janela). */
  const PREVIA = params.get('previa') === '1';
  if (PREVIA) raiz.dataset.previa = '1';
  const palco = document.getElementById('palco');
  const cartao = document.getElementById('cartao');
  const painelGlossario = document.getElementById('painel-glossario');
  const painelIndice = document.getElementById('painel-indice');
  const painelMapa = document.getElementById('painel-mapa');
  const telaNeutra = document.getElementById('tela-neutra');
  const contador = document.getElementById('contador');
  const botaoRetorno = document.getElementById('retorno-reserva');

  const todos = Array.from(document.querySelectorAll('.quadro'));
  const principais = todos.filter((q) => q.dataset.tipo !== 'reserva');
  const porId = new Map(todos.map((q) => [q.id, q]));
  const DUR_MAX = 300;

  const estado = {
    quadro: principais.length ? principais[0].id : '', passo: 1, passos: 1,
    sobreposicao: null, pilha: [], destaque: null, tela: 'normal',
    animacao: !PREVIA && !window.matchMedia('(prefers-reduced-motion: reduce)').matches
  };

  /* ---------- utilidades ---------- */
  function atual() { return porId.get(estado.quadro); }
  function totalPassos(q) {
    if (!q) return 1;
    if (q.dataset.tipo === 'reserva') return Math.max(1, q.querySelectorAll('.pagina').length);
    return Math.max(1, parseInt(q.dataset.passos || '1', 10));
  }
  function esc(s) { return (window.CSS && CSS.escape) ? CSS.escape(s) : String(s).replace(/[^\w-]/g, '\\$&'); }
  function copiaSobreposicao(so) { return so ? { tipo: so.tipo, id: so.id || null } : null; }
  /* origem empilhada de uma reserva aberta: para onde Esc, Backspace e o botão "← voltar a Qnn" devolvem
     (null fora de reserva ou com a pilha vazia) */
  function retorno() {
    const q = atual();
    if (!q || q.dataset.tipo !== 'reserva' || !estado.pilha.length) return null;
    const s = estado.pilha[estado.pilha.length - 1];
    return { quadro: s.quadro, passo: s.passo };
  }
  /* o que está aberto no palco: {aprofundamento: id ou null, painel: 'glossario' | 'indice' | 'mapa' | null,
     termo: chave do glossário em foco ou null}; null quando nada está aberto */
  function aberto() {
    const so = estado.sobreposicao;
    if (!so) return null;
    return {
      aprofundamento: so.tipo === 'aprofundamento' ? so.id : null,
      painel: so.tipo === 'aprofundamento' ? null : so.tipo,
      termo: so.tipo === 'glossario' ? (so.id || null) : null
    };
  }
  function snapshot() {
    return {
      quadro: estado.quadro, passo: estado.passo, passos: estado.passos,
      sobreposicao: copiaSobreposicao(estado.sobreposicao),
      pilha: estado.pilha.map((s) => ({ quadro: s.quadro, passo: s.passo, sobreposicao: copiaSobreposicao(s.sobreposicao) })),
      destaque: estado.destaque, tela: estado.tela, animacao: estado.animacao,
      retorno: retorno(),   // campo acrescentado (o envelope e os demais campos não mudam)
      aberto: aberto()      // idem: o que está aberto no palco, para o console refletir os seus botões
    };
  }

  /* ---------- alvos de aprofundamento ---------- */
  function marcarAlvos() {
    document.querySelectorAll('template.aprofundamento').forEach((t) => {
      const q = t.closest('.quadro');
      if (!q || !t.dataset.alvo) return;
      const h3 = t.content.querySelector('h3');
      const rotulo = h3 ? h3.textContent.trim() : t.dataset.id;
      q.querySelectorAll(t.dataset.alvo).forEach((el) => {
        if (el.dataset.aprofundar) return;
        el.dataset.aprofundar = t.dataset.id;
        el.setAttribute('role', 'button');
        el.setAttribute('aria-label', rotulo);
        if (params.get('modo') === 'livre') el.setAttribute('tabindex', '0');
      });
    });
  }
  function achaTemplate(id) {
    const q = atual();
    const seletor = 'template.aprofundamento[data-id="' + id + '"]';
    return (q && q.querySelector(seletor)) || document.querySelector(seletor);
  }

  /* ---------- revelação ---------- */
  function elementosDe(raizEl, tok) {
    const t = esc(tok);
    return raizEl.querySelectorAll('[data-serie="' + t + '"],[data-painel="' + t + '"],[data-anotacao="' + t + '"]');
  }
  /* fantasma: com data-fantasma no elemento ou num ancestral, o que ainda não entrou reserva o lugar:
     'moldura' (padrão) mostra só a caixa vazia; 'esmaecido' mostra o conteúdo apagado (dentro de SVG, sempre esmaecido) */
  function marcarFantasma(el, oculto) {
    const dono = oculto ? el.closest('[data-fantasma]') : null;
    // padrão: esmaecido (a composição final aparece apagada); 'moldura' só quando pedido, e só para o próprio
    // elemento ou para os filhos diretos do dono (dentro de um cartão já visível, a moldura leria "não carregou")
    let modo = dono ? (dono.dataset.fantasma === 'moldura' ? 'moldura' : 'esmaecido') : null;
    if (modo === 'moldura' && !(el instanceof SVGElement) && dono !== el && dono !== el.parentElement) modo = null;
    if (modo && el instanceof SVGElement) modo = 'esmaecido';
    el.classList.toggle('fantasma-moldura', modo === 'moldura');
    el.classList.toggle('fantasma-esmaecido', modo === 'esmaecido');
  }
  function revelarFigura(fig, passo) {
    const passos = (fig.dataset.revelar || '').split('|').map((s) => s.trim().split(/\s+/).filter(Boolean));
    const tudo = Array.from(new Set(passos.flat()));
    const achou = tudo.some((tok) => elementosDe(fig, tok).length);
    if (!achou) return;   // o gerador ainda não emitiu data-serie/data-painel: mostra tudo
    const visiveis = new Set(passos.slice(0, passo).flat());
    tudo.forEach((tok) => elementosDe(fig, tok).forEach((el) => {
      const oculto = !visiveis.has(tok);
      el.classList.toggle('por-revelar', oculto);
      marcarFantasma(el, oculto);
    }));
  }
  function aplicarMapa(m, passo) {
    const svg = m.querySelector('.espinha');
    if (!svg) return;
    if (m.dataset.revelarEtapas) {
      const segs = m.dataset.revelarEtapas.split('|').map((s) => s.trim().split(/\s+/).filter(Boolean));
      const vis = new Set(segs.slice(0, passo).flat());
      segs.flat().forEach((id) => svg.querySelectorAll('[data-etapa="' + esc(id) + '"]').forEach((g) => g.classList.toggle('oculta', !vis.has(id))));
    }
    if (m.dataset.acender) {
      const segs = m.dataset.acender.split('|').map((s) => s.trim().split(/\s+/).filter(Boolean));
      const ac = new Set(segs.slice(0, passo).flat());
      svg.classList.toggle('tem-acesa', ac.size > 0);
      svg.querySelectorAll('[data-etapa]').forEach((g) => g.classList.toggle('acesa', ac.has(g.dataset.etapa)));
    }
  }
  function aplicarPasso(q) {
    if (q.dataset.tipo === 'reserva') {
      q.querySelectorAll('.pagina').forEach((p, i) => p.classList.toggle('ativa', i + 1 === estado.passo));
      return;
    }
    q.querySelectorAll('[data-passo]').forEach((el) => {
      const oculto = parseInt(el.dataset.passo, 10) > estado.passo;
      el.classList.toggle('por-revelar', oculto);
      marcarFantasma(el, oculto);
    });
    q.querySelectorAll('figure[data-revelar]').forEach((f) => revelarFigura(f, estado.passo));
    q.querySelectorAll('.mapa').forEach((m) => aplicarMapa(m, estado.passo));
  }

  /* ---------- sobreposições ---------- */
  let ultimoAlvo = null;   // último elemento clicado ou focado que abriu um aprofundamento
  function renderCartao() {
    const so = estado.sobreposicao;
    if (!so || so.tipo !== 'aprofundamento') { cartao.hidden = true; return; }
    const t = achaTemplate(so.id);
    if (!t) { cartao.hidden = true; return; }
    cartao.replaceChildren(t.content.cloneNode(true));
    const reserva = t.dataset.reserva;
    if (reserva && porId.has(reserva)) {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'abrir-detalhe'; b.textContent = 'abrir o detalhe';
      b.addEventListener('click', () => { empilhar(); irPara(reserva, 1); render(); });
      cartao.appendChild(b);
    }
    // o cartão vai para o lado oposto ao alvo clicado (o mesmo alvo continua clicável para fechar); sem clique, o primeiro alvo
    const q = atual();
    const alvo = (ultimoAlvo && q && q.contains(ultimoAlvo) && ultimoAlvo.dataset.aprofundar === so.id) ? ultimoAlvo
      : (q && q.querySelector('[data-aprofundar="' + esc(so.id) + '"]'));
    let lado = 'dir';
    if (alvo) {
      const r = alvo.getBoundingClientRect(); const pr = palco.getBoundingClientRect();
      lado = (r.left + r.width / 2 - pr.left) < pr.width / 2 ? 'dir' : 'esq';
    }
    cartao.className = 'cartao-aprof ' + lado;
    cartao.hidden = false;
  }
  function renderGlossario() {
    const so = estado.sobreposicao;
    if (!so || so.tipo !== 'glossario') { painelGlossario.hidden = true; return; }
    const q = atual();
    const chaves = (q && q.dataset.termos ? q.dataset.termos.split('|') : []).map((s) => s.trim()).filter(Boolean);
    const bloco = painelGlossario.querySelector('#gl-neste');
    bloco.replaceChildren();
    chaves.forEach((c) => {
      const item = painelGlossario.querySelector('.gl-item[data-chave="' + esc(c) + '"], .gl-item[data-nome="' + esc(c) + '"]');
      if (item) bloco.appendChild(item.cloneNode(true));
    });
    painelGlossario.querySelector('#gl-neste-titulo').hidden = bloco.children.length === 0;
    painelGlossario.querySelectorAll('.gl-item.foco').forEach((e) => e.classList.remove('foco'));
    painelGlossario.hidden = false;
    if (so.id) {
      const alvo = painelGlossario.querySelector('#gl-neste .gl-item[data-chave="' + esc(so.id) + '"]') ||
        painelGlossario.querySelector('.gl-item[data-chave="' + esc(so.id) + '"]');
      if (alvo) { alvo.classList.add('foco'); alvo.scrollIntoView({ block: 'center' }); }
    } else { painelGlossario.scrollTop = 0; }
  }
  function renderIndice() {
    const aberto = estado.sobreposicao && estado.sobreposicao.tipo === 'indice';
    painelIndice.hidden = !aberto;
    if (!aberto) return;
    painelIndice.querySelectorAll('button[data-ir]').forEach((b) => {
      const ativo = b.dataset.ir === estado.quadro;
      b.setAttribute('aria-current', ativo ? 'true' : 'false');
      if (ativo) b.focus({ preventScroll: true });
    });
  }
  function renderMapa() {
    const aberto = estado.sobreposicao && estado.sobreposicao.tipo === 'mapa';
    painelMapa.hidden = !aberto;
  }

  /* ---------- render ---------- */
  function render(silencioso) {
    const q = atual();
    estado.passos = totalPassos(q);
    if (estado.passo > estado.passos) estado.passo = estado.passos;
    if (estado.passo < 1) estado.passo = 1;
    todos.forEach((e) => e.classList.toggle('ativo', e === q));
    // bolinhas de passo (só em quadros com mais de um passo): a atual acesa, as já vistas em tom intermediário
    if (q) q.querySelectorAll('.passos-ind i').forEach((b, i) => {
      b.classList.toggle('atual', i + 1 === estado.passo);
      b.classList.toggle('visto', i + 1 < estado.passo);
    });
    if (q) aplicarPasso(q);
    // reserva aberta a partir de um quadro, de um aprofundamento ou do console: botão de retorno no canto
    const ret = retorno();
    if (botaoRetorno) {
      botaoRetorno.hidden = !ret || PREVIA;
      if (ret) {
        botaoRetorno.querySelector('.retorno-id').textContent = ret.quadro;
        botaoRetorno.setAttribute('aria-label', 'voltar a ' + ret.quadro + ', passo ' + ret.passo);
      }
    }
    renderCartao(); renderGlossario(); renderIndice(); renderMapa();
    telaNeutra.hidden = estado.tela !== 'neutra';
    raiz.dataset.animacao = estado.animacao ? 'ligada' : 'desligada';
    document.querySelectorAll('.alvo-destacado').forEach((e) => e.classList.remove('alvo-destacado'));
    const idAlvo = estado.destaque || (estado.sobreposicao && estado.sobreposicao.tipo === 'aprofundamento' ? estado.sobreposicao.id : null);
    if (idAlvo && q) q.querySelectorAll('[data-aprofundar="' + esc(idAlvo) + '"]').forEach((e) => e.classList.add('alvo-destacado'));
    if (silencioso) return;
    contador.textContent = estado.quadro + ', passo ' + estado.passo + ' de ' + estado.passos;
    if (!PREVIA) try { history.replaceState(null, '', '#' + estado.quadro + (estado.passos > 1 ? '/' + estado.passo : '')); } catch (e) { /* file:// restrito */ }
    if (canal) canal.enviar('estado', snapshot());
  }

  /* ---------- navegação ---------- */
  function empilhar() {
    estado.pilha.push({ quadro: estado.quadro, passo: estado.passo, sobreposicao: copiaSobreposicao(estado.sobreposicao) });
  }
  function irPara(id, passo) {
    if (!porId.has(id)) return false;
    estado.quadro = id;
    estado.passos = totalPassos(porId.get(id));
    estado.passo = passo === 'final' ? estado.passos : Math.min(Math.max(1, parseInt(passo || 1, 10) || 1), estado.passos);
    estado.sobreposicao = null; estado.destaque = null;
    return true;
  }
  function indiceAtual() { return principais.indexOf(atual()); }
  function ehReserva() { const q = atual(); return !!q && q.dataset.tipo === 'reserva'; }
  function fecharParaAvancar() {
    const so = estado.sobreposicao;
    if (!so) return true;
    if (so.tipo === 'aprofundamento' || so.tipo === 'glossario') { estado.sobreposicao = null; return true; }
    return false;
  }
  function avancar() {
    if (!fecharParaAvancar()) return;
    if (estado.passo < estado.passos) estado.passo++;
    else if (!ehReserva()) { const i = indiceAtual(); if (i >= 0 && i < principais.length - 1) irPara(principais[i + 1].id, 1); }
    render();
  }
  function recuar() {
    if (!fecharParaAvancar()) return;
    if (estado.passo > 1) estado.passo--;
    else if (!ehReserva()) { const i = indiceAtual(); if (i > 0) irPara(principais[i - 1].id, 'final'); }
    render();
  }
  function quadroSeguinte() {
    if (ehReserva() || !fecharParaAvancar()) return;
    const i = indiceAtual();
    if (i >= 0 && i < principais.length - 1) irPara(principais[i + 1].id, 'final');
    render();
  }
  function quadroAnterior() {
    if (ehReserva() || !fecharParaAvancar()) return;
    const i = indiceAtual();
    if (i > 0) irPara(principais[i - 1].id, 'final');
    render();
  }
  function ir(id, passo, comEmpilhar) {
    if (!porId.has(id)) return;
    if (comEmpilhar) empilhar();
    irPara(id, passo);
    render();
  }
  function fecharSobreposicao() {
    if (!estado.sobreposicao) return false;
    estado.sobreposicao = null; estado.destaque = null; render();
    return true;
  }
  function voltar() {
    if (fecharSobreposicao()) return;
    if (!estado.pilha.length) return;
    const s = estado.pilha.pop();
    irPara(s.quadro, s.passo);
    estado.sobreposicao = copiaSobreposicao(s.sobreposicao);
    render();
  }
  function aprofundar(id) {
    if (!id || !achaTemplate(id)) return;
    // alternância: o mesmo alvo, a mesma tecla ou o mesmo comando fecha o que abriu
    if (estado.sobreposicao && estado.sobreposicao.tipo === 'aprofundamento' && estado.sobreposicao.id === id) { fecharSobreposicao(); return; }
    estado.sobreposicao = { tipo: 'aprofundamento', id: id };
    render();
  }
  function glossario(chave) {
    const so = estado.sobreposicao;
    if (so && so.tipo === 'glossario' && (!chave || so.id === chave)) { fecharSobreposicao(); return; }
    estado.sobreposicao = { tipo: 'glossario', id: chave || null };
    render();
  }
  function indice() {
    if (estado.sobreposicao && estado.sobreposicao.tipo === 'indice') { fecharSobreposicao(); return; }
    estado.sobreposicao = { tipo: 'indice', id: null }; render();
  }
  function mapa() {
    if (estado.sobreposicao && estado.sobreposicao.tipo === 'mapa') { fecharSobreposicao(); return; }
    estado.sobreposicao = { tipo: 'mapa', id: null }; render();
  }
  function destacar(alvo) { estado.destaque = alvo || null; render(); }
  function tela(valor) {
    estado.tela = valor ? (valor === 'neutra' ? 'neutra' : 'normal') : (estado.tela === 'neutra' ? 'normal' : 'neutra');
    render();
  }
  function animacao(valor) {
    estado.animacao = typeof valor === 'boolean' ? valor : !estado.animacao;
    render();
  }

  /* ações aceitas pelo palco: a mesma lista de DefesaProtocolo.ACOES */
  const EXEC = {
    "avancar": () => avancar(),
    "recuar": () => recuar(),
    "quadro-seguinte": () => quadroSeguinte(),
    "quadro-anterior": () => quadroAnterior(),
    "ir": (d) => ir(d.quadro, d.passo, !!d.empilhar),
    "voltar": () => voltar(),
    "aprofundar": (d) => aprofundar(d.id),
    "fechar": () => fecharSobreposicao(),
    "glossario": (d) => glossario(d.chave),
    "indice": () => indice(),
    "mapa": () => mapa(),
    "destacar": (d) => destacar(d.alvo),
    "tela": (d) => tela(d.valor || d.tela),
    "animacao": (d) => animacao(d.valor)
  };

  /* ---------- protocolo ---------- */
  let canal = null;
  function abrirCanal() {
    try {
      canal = P.criar({
        de: 'palco',
        aoReceber: (msg, transporte) => {
          if (msg.tipo === 'comando' && msg.dados && EXEC[msg.dados.acao]) EXEC[msg.dados.acao](msg.dados);
          else if (msg.tipo === 'ola') canal.enviar('ola-resp', snapshot());
          else if (msg.tipo === 'eco') canal.enviar('eco', { transporte: transporte });
        }
      });
      setInterval(() => canal.enviar('pulso', snapshot()), 1000);
    } catch (e) { canal = null; }
  }
  /* ?acompanhar=1 (aba da autora que recarrega a cada 4 s) é só leitura, como a prévia: não abre o protocolo, não
     publica estado nem pulso e não obedece a comandos; senão, a cada recarga ela se reanunciaria ao console */
  const ACOMPANHAR = params.get('acompanhar') === '1' && !PREVIA;
  if (ACOMPANHAR) raiz.dataset.acompanhar = '1';
  if (!PREVIA && !ACOMPANHAR) abrirCanal();   // a prévia e a aba que acompanha não falam pelo protocolo

  /* ---------- teclado ---------- */
  let pendente = null; let pendenteTempo = 0;
  function moverFoco(lista, passo) {
    const itens = Array.from(lista.querySelectorAll('button'));
    if (!itens.length) return;
    let i = itens.indexOf(document.activeElement);
    i = i < 0 ? 0 : Math.min(Math.max(0, i + passo), itens.length - 1);
    itens[i].focus();
  }
  function tecla(ev) {
    if (PREVIA || ev.ctrlKey || ev.altKey || ev.metaKey) return;
    const k = ev.key;
    const so = estado.sobreposicao ? estado.sobreposicao.tipo : null;
    if (pendente) {
      if (/^\d$/.test(k) && Date.now() - pendenteTempo < 2500) {
        pendente.digitos += k; pendenteTempo = Date.now(); ev.preventDefault();
        if (pendente.digitos.length === 2) {
          const id = pendente.letra.toUpperCase() + pendente.digitos;
          pendente = null;
          if (porId.has(id)) { empilhar(); irPara(id, 1); render(); }
        }
        return;
      }
      pendente = null;
    }
    if (so === 'indice' && ['ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowLeft', 'Enter'].includes(k)) {
      ev.preventDefault();
      if (k === 'Enter') { const f = document.activeElement; if (f && f.dataset && f.dataset.ir) { estado.sobreposicao = null; irPara(f.dataset.ir, 'final'); render(); } }
      else moverFoco(painelIndice, (k === 'ArrowDown' || k === 'ArrowRight') ? 1 : -1);
      return;
    }
    if ((so === 'glossario') && (k === 'ArrowDown' || k === 'ArrowUp')) {
      painelGlossario.scrollBy({ top: (k === 'ArrowDown' ? 1 : -1) * palco.clientWidth * 0.06 }); ev.preventDefault(); return;
    }
    switch (k) {
      case 'ArrowRight': case 'ArrowDown': case 'PageDown': case ' ': case 'Enter':
        if (k === 'Enter' && document.activeElement && document.activeElement.dataset && document.activeElement.dataset.aprofundar) { ultimoAlvo = document.activeElement; aprofundar(document.activeElement.dataset.aprofundar); break; }
        if (ev.shiftKey && k === 'ArrowRight') quadroSeguinte(); else avancar(); break;
      case 'ArrowLeft': case 'ArrowUp': case 'PageUp':
        if (ev.shiftKey && k === 'ArrowLeft') quadroAnterior(); else recuar(); break;
      case 'Home': if (principais.length) { estado.pilha = []; irPara(principais[0].id, 1); render(); } break;
      case 'End': if (principais.length) { estado.pilha = []; irPara(principais[principais.length - 1].id, 'final'); render(); } break;
      case 'Escape': case 'Backspace': voltar(); break;
      case 'g': case 'G': glossario(null); break;
      case 'i': case 'I': indice(); break;
      case 'm': case 'M': mapa(); break;
      case 'b': case 'B': tela(); break;
      case 'A': animacao(); break;
      case 'r': case 'R': case 'q': case 'Q': pendente = { letra: k.toLowerCase(), digitos: '' }; pendenteTempo = Date.now(); break;
      default: return;
    }
    ev.preventDefault();
  }
  document.addEventListener('keydown', tecla);

  /* ---------- cliques ---------- */
  /* duplo clique: um clique de ponteiro que chega menos de 350 ms depois de um clique que abriu, fechou ou alternou uma
     sobreposição, ou que acionou o retorno, é ignorado (sem ação e sem propagar). Na captura, antes de qualquer ouvinte;
     a marca é posta por um ouvinte registrado depois do principal. Teclado e protocolo não passam por aqui. */
  const DUPLO_CLIQUE_MS = 350;
  let marcaClique = -Infinity, sobreposicaoAntes = null;
  const chaveSobreposicao = () => JSON.stringify(estado.sobreposicao);
  document.addEventListener('click', (ev) => {
    if (PREVIA) return;
    if (ev.timeStamp - marcaClique < DUPLO_CLIQUE_MS) { ev.preventDefault(); ev.stopImmediatePropagation(); ev.stopPropagation(); return; }
    sobreposicaoAntes = chaveSobreposicao();
  }, true);
  /* com algo aberto, o clique fora do cartão ou do painel só fecha: não avança passo, não abre outro aprofundamento
     nem aciona controle (o clique no próprio alvo ou no botão que abriu também cai aqui: alternância) */
  function painelAberto() {
    const so = estado.sobreposicao;
    if (!so) return null;
    return { aprofundamento: cartao, glossario: painelGlossario, indice: painelIndice, mapa: painelMapa }[so.tipo] || null;
  }
  // o índice e o mapa ocupam o palco inteiro: o fundo do painel conta como fora; dentro, só os itens e os títulos
  function dentroDoPainel(caixa, alvo) {
    if (!caixa.contains(alvo)) return false;
    if (caixa === cartao || caixa === painelGlossario) return true;
    return !!alvo.closest('button, a, li, h2, h3, .dica, [data-etapa]');
  }
  document.addEventListener('click', (ev) => {
    if (PREVIA) return;
    const alvo = ev.target instanceof Element ? ev.target : null;
    if (!alvo) return;
    const caixa = painelAberto();
    if (caixa && !dentroDoPainel(caixa, alvo)) { ev.preventDefault(); ev.stopPropagation(); fecharSobreposicao(); return; }
    const termo = alvo.closest('.termo[data-chave]');
    if (termo) { glossario(termo.dataset.chave); return; }
    const salto = alvo.closest('button[data-ir]');
    if (salto) {
      if (painelIndice.contains(salto)) { estado.sobreposicao = null; irPara(salto.dataset.ir, 'final'); render(); }
      else { empilhar(); estado.sobreposicao = null; irPara(salto.dataset.ir, 1); render(); }
      return;
    }
    if (painelMapa.contains(alvo)) {
      const g = alvo.closest('[data-etapa]');
      if (g && g.dataset.destino && porId.has(g.dataset.destino)) { empilhar(); estado.sobreposicao = null; irPara(g.dataset.destino, 1); render(); }
      return;
    }
    const a = alvo.closest('[data-aprofundar]');
    if (a && !cartao.contains(a)) { ultimoAlvo = a; aprofundar(a.dataset.aprofundar); return; }
    const ctl = alvo.closest('[data-controle]');
    if (ctl && EXEC[ctl.dataset.controle]) EXEC[ctl.dataset.controle]({});
  });

  document.addEventListener('click', (ev) => {
    if (PREVIA) return;
    const alvo = ev.target instanceof Element ? ev.target : null;
    if (chaveSobreposicao() !== sobreposicaoAntes || (alvo && alvo.closest('#retorno-reserva'))) marcaClique = ev.timeStamp;
  });

  /* ponteiro: o contorno de hover só aparece depois que o ponteiro se mexe dentro do deck */
  let tempoPonteiro = 0;
  palco.addEventListener('mousemove', () => {
    if (PREVIA) return;
    raiz.dataset.ponteiro = 'ativo';
    clearTimeout(tempoPonteiro);
    tempoPonteiro = setTimeout(() => { delete raiz.dataset.ponteiro; }, 3000);
  });

  /* ---------- modos por URL ---------- */
  if (params.get('tema') === 'academico') raiz.dataset.tema = 'academico';
  if (params.get('modo') === 'livre') raiz.dataset.modo = 'livre';
  if (ACOMPANHAR) {
    // recarrega a cada poucos segundos; o hash (#Q27/2) mantém quadro e passo
    setTimeout(function recarregar() { location.reload(); }, 4000);
  }

  /* ---------- verificação de estouro (?verificar=1) ---------- */
  function descrever(el) {
    return el.tagName.toLowerCase() + (el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\s+/).join('.') : '');
  }
  const PISO = parseFloat(getComputedStyle(raiz).getPropertyValue('--fs-piso')) || 1.7;   // piso de letra, em u
  function medir(q, passo, saida) {
    const pr = palco.getBoundingClientRect();
    const u = pr.width / 100;
    const reg = (tipo, detalhe) => saida.push({ quadro: q.id, passo: passo, tipo: tipo, detalhe: detalhe });
    if (q.scrollHeight > q.clientHeight + 1) reg('quadro', 'scrollHeight ' + q.scrollHeight + ' > ' + q.clientHeight);
    ['header', '.corpo', 'footer'].forEach((s) => {
      const e = q.querySelector(s);
      if (e && (e.scrollHeight > e.clientHeight + 0.6 * u || e.scrollWidth > e.clientWidth + 1)) reg('bloco', s + ' ' + e.scrollWidth + 'x' + e.scrollHeight + ' > ' + e.clientWidth + 'x' + e.clientHeight);
    });
    const corpo = q.querySelector('.corpo'); const cab = q.querySelector('header');
    if (corpo && cab && cab.getBoundingClientRect().bottom > corpo.getBoundingClientRect().top + 1 && q.dataset.tipo !== 'reserva')
      reg('sobreposicao', 'cabeçalho invade o corpo');
    q.querySelectorAll('*').forEach((el) => {
      if (el.closest('template') || el.closest('.por-revelar') || el.closest('.oculta')) return;
      const cs = getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden') return;
      const inSvg = el.closest('svg') && el.tagName.toLowerCase() !== 'svg';
      if (!inSvg) {
        const r = el.getBoundingClientRect();
        if (r.width && r.height && (r.right > pr.right + 1 || r.bottom > pr.bottom + 1 || r.left < pr.left - 1 || r.top < pr.top - 1)) reg('fora-do-palco', descrever(el));
      }
      const tem = Array.from(el.childNodes).some((n) => n.nodeType === 3 && n.textContent.trim());
      if (!tem || ['SUB', 'SUP', 'STYLE', 'SCRIPT', 'title', 'desc', 'TITLE', 'DESC'].includes(el.tagName)) return;
      let fs = parseFloat(cs.fontSize);
      if (el.ownerSVGElement && typeof el.getScreenCTM === 'function') { const m = el.getScreenCTM(); if (m) fs = fs * m.a; }
      if (fs < PISO * u * 0.97) reg('letra', descrever(el) + ' ' + (fs / u).toFixed(2) + 'u');
    });
    // nada do cabeçalho passa da sua caixa (ex.: a marca de posição do progresso no último quadro)
    if (cab) {
      const rc = cab.getBoundingClientRect();
      cab.querySelectorAll('*').forEach((el) => {
        if (el.closest('svg')) return;
        const r = el.getBoundingClientRect();
        if (r.width && (r.right > rc.right + 0.5 || r.left < rc.left - 0.5)) reg('cabecalho', descrever(el) + ' passa da caixa do cabeçalho');
      });
    }
    // glossário do rodapé nunca cortado (sem reticências nem estouro do item)
    q.querySelectorAll('.glossa .item').forEach((it) => {
      if (it.scrollHeight > it.clientHeight + 1 || it.scrollWidth > it.clientWidth + 1) reg('glossario', 'item do glossário cortado: ' + it.textContent.trim().slice(0, 40));
    });
    // o canto (bolinhas e id) não encosta em texto do corpo nem do rodapé
    const canto = q.querySelector('.canto');
    if (canto) {
      const rc = canto.getBoundingClientRect(); const folga = 0.3 * u;
      const toca = Array.from(q.querySelectorAll('.corpo *, .pe *')).find((el) => {
        if (el.closest('svg') || el.closest('.por-revelar') || el.closest('.sr')) return false;
        return Array.from(el.childNodes).some((n) => {
          if (n.nodeType !== 3 || !n.textContent.trim()) return false;
          const rg = document.createRange(); rg.selectNodeContents(n);
          return Array.from(rg.getClientRects()).some((r) => r.width > 1 && r.right > rc.left - folga && r.left < rc.right + folga && r.bottom > rc.top - folga && r.top < rc.bottom + folga);
        });
      });
      if (toca) reg('canto', 'canto encosta em ' + descrever(toca));
    }
    // textos de SVG desenhado à mão que se tocam (espinha, ilustrações; as figuras do gerador ficam de fora)
    q.querySelectorAll('svg').forEach((svg) => {
      if (svg.classList.contains('figura') || svg.closest('.por-revelar') || svg.classList.contains('amostra')) return;
      const caixas = [];
      svg.querySelectorAll('text').forEach((t) => {
        if (t.closest('.oculta') || t.closest('.por-revelar')) return;
        const cs = getComputedStyle(t);
        if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return;
        const r = t.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) return;
        const m = t.getScreenCTM(); const fs = parseFloat(cs.fontSize) * (m ? m.a : 1);
        const cy = (r.top + r.bottom) / 2, h = fs * 0.72;
        caixas.push({ t: t, l: r.left, r: r.right, a: cy - h / 2, b: cy + h / 2 });
      });
      for (let i = 0; i < caixas.length; i++) {
        for (let j = i + 1; j < caixas.length; j++) {
          const a = caixas[i], b = caixas[j];
          if (Math.min(a.r, b.r) - Math.max(a.l, b.l) > 1 && Math.min(a.b, b.b) - Math.max(a.a, b.a) > 1) {
            reg('svg-texto', '"' + a.t.textContent.trim().slice(0, 24) + '" × "' + b.t.textContent.trim().slice(0, 24) + '"'); return;
          }
        }
      }
    });
    // no mapa, texto que cruza ou encosta numa linha, fio, colchete ou borda de retângulo (o retângulo do próprio nó fica
    // de fora; os selos de objetivo ficam de fora). Faixa da letra quase inteira (do alto das maiúsculas ao pé das
    // descendentes) e contorno amostrado ao longo de cada forma com traço
    q.querySelectorAll('svg.espinha').forEach((svg) => {
      if (svg.closest('.por-revelar')) return;
      const visivel = (el) => {
        if (el.closest('.oculta') || el.closest('.por-revelar') || el.closest('.selo-obj')) return false;
        const cs = getComputedStyle(el);
        return cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity) !== 0;
      };
      const formas = Array.from(svg.querySelectorAll('path, line, polyline, polygon, rect')).filter((g) => {
        if (!visivel(g)) return false;
        const cs = getComputedStyle(g);
        return cs.stroke && cs.stroke !== 'none' && parseFloat(cs.strokeWidth) > 0 && typeof g.getTotalLength === 'function';
      }).map((g) => {
        const m = g.getScreenCTM(); const L = g.getTotalLength(); const pts = [];
        const passo = Math.max(0.5, L / 600);
        for (let s = 0; s <= L; s += passo) { const p = g.getPointAtLength(s); pts.push(m ? p.matrixTransform(m) : p); }
        const meio = parseFloat(getComputedStyle(g).strokeWidth) * (m ? m.a : 1) / 2;
        return { g: g, pts: pts, meio: meio };
      });
      const achou = Array.from(svg.querySelectorAll('text')).some((t) => {
        if (!visivel(t)) return false;
        const r = t.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) return false;
        const caixa = { l: r.left, r: r.right, a: r.top + 0.1 * r.height, b: r.bottom - 0.05 * r.height };
        const dono = t.closest('[data-etapa]'); const proprio = dono ? dono.querySelector('rect.no') : null;
        const bate = formas.find((f) => f.g !== proprio && f.pts.some((p) => p.x > caixa.l - f.meio - 1 && p.x < caixa.r + f.meio + 1 &&
          p.y > caixa.a - f.meio - 1 && p.y < caixa.b + f.meio + 1));
        if (bate) reg('svg-linha', '"' + t.textContent.trim().slice(0, 30) + '" toca ' + bate.g.tagName + '.' + (bate.g.getAttribute('class') || ''));
        return !!bate;
      });
      return achou;
    });
    // textos do corpo que se sobrepõem ou se tocam (faixa da letra, não a entrelinha)
    if (corpo) {
      const caixas = [];
      corpo.querySelectorAll('*').forEach((el) => {
        if (el.closest('svg') || el.closest('template') || el.closest('.por-revelar') || el.closest('.oculta') || el.closest('.sr')) return;
        const cs = getComputedStyle(el);
        if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return;
        const fs = parseFloat(cs.fontSize);
        Array.from(el.childNodes).forEach((n) => {
          if (n.nodeType !== 3 || !n.textContent.trim()) return;
          const rg = document.createRange(); rg.selectNodeContents(n);
          Array.from(rg.getClientRects()).forEach((r) => {
            if (r.width < 1) return;
            const cy = (r.top + r.bottom) / 2, h = fs * 0.72;
            caixas.push({ el: el, l: r.left, r: r.right, t: cy - h / 2, b: cy + h / 2 });
          });
        });
      });
      for (let i = 0; i < caixas.length; i++) {
        for (let j = i + 1; j < caixas.length; j++) {
          const a = caixas[i], b = caixas[j];
          if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
          const dx = Math.min(a.r, b.r) - Math.max(a.l, b.l), dy = Math.min(a.b, b.b) - Math.max(a.t, b.t);
          if (dx > 1 && dy > 1) { reg('sobreposicao', descrever(a.el) + ' × ' + descrever(b.el)); return; }
        }
      }
    }
  }
  function verificar() {
    const salvo = { quadro: estado.quadro, passo: estado.passo, sobreposicao: estado.sobreposicao };
    const saida = [];
    estado.sobreposicao = null;
    todos.forEach((q) => {
      const n = totalPassos(q);
      const reserva = q.dataset.tipo === 'reserva';
      for (let p = 1; p <= n; p++) {
        estado.quadro = q.id; estado.passo = p; render(true);
        medir(q, p, saida);
        // nas reservas, mede também o botão de retorno como se houvesse origem empilhada (rótulo mais largo: Q27)
        if (reserva && botaoRetorno) {
          botaoRetorno.querySelector('.retorno-id').textContent = 'Q27'; botaoRetorno.hidden = false;
          const rb = botaoRetorno.getBoundingClientRect(); const pr = palco.getBoundingClientRect();
          q.querySelectorAll('header *, .corpo *').forEach((el) => {
            if (el.closest('svg') || el.closest('.por-revelar')) return;
            if (!Array.from(el.childNodes).some((nd) => nd.nodeType === 3 && nd.textContent.trim())) return;
            const r = el.getBoundingClientRect();
            if (r.width && r.right > rb.left + 1 && r.left < rb.right - 1 && r.bottom > rb.top + 1 && r.top < rb.bottom - 1)
              saida.push({ quadro: q.id, passo: p, tipo: 'retorno', detalhe: 'botão de retorno sobre ' + descrever(el) });
          });
          if (rb.right > pr.right + 1 || rb.top < pr.top - 1) saida.push({ quadro: q.id, passo: p, tipo: 'retorno', detalhe: 'botão fora do palco' });
          botaoRetorno.hidden = true;
        }
      }
    });
    estado.quadro = salvo.quadro; estado.passo = salvo.passo; estado.sobreposicao = salvo.sobreposicao; render(true);
    window.__estouros = saida;
    raiz.dataset.estouro = String(saida.length);
    raiz.dataset.verificado = '1';
  }

  /* ---------- partida ---------- */
  marcarAlvos();
  (function iniciar() {
    const m = /^#(Q\d{2}|R\d{2})(?:\/(\d+))?$/.exec(location.hash);
    if (m && porId.has(m[1])) irPara(m[1], m[2] || 1);
    else if (principais.length) irPara(principais[0].id, 1);
    render();
    if (params.get('verificar') === '1') {
      const rodar = () => verificar();
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(rodar); else rodar();
    }
  })();
  window.addEventListener('hashchange', () => {
    const m = /^#(Q\d{2}|R\d{2})(?:\/(\d+))?$/.exec(location.hash);
    if (m && porId.has(m[1]) && (m[1] !== estado.quadro || parseInt(m[2] || '1', 10) !== estado.passo)) { irPara(m[1], m[2] || 1); render(); }
  });
  window.DefesaDeck = { estado: estado, snapshot: snapshot, executar: (d) => { if (EXEC[d.acao]) EXEC[d.acao](d); }, DUR_MAX: DUR_MAX, previa: PREVIA,
    // o que as bolinhas mostram (o console lê o mesmo de snapshot().passo e .passos, sem mudar o envelope)
    passos: () => ({ quadro: estado.quadro, passo: estado.passo, passos: estado.passos }),
    // origem empilhada da reserva aberta ({quadro, passo} ou null), a mesma de snapshot().retorno
    retorno: retorno,
    // o que está aberto no palco (o mesmo de snapshot().aberto)
    aberto: aberto };
})();
