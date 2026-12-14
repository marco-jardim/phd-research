/* protocolo.js: envelope, transportes e deduplicação, comuns ao palco (deck.js) e ao console (apoio.js).
   Envelope: {"p":"defesa-online","v":1,"sessao":"...","de":"palco"|"apoio","tipo":...,"seq":n,"t":ms,"dados":{...}}
   Transportes (todos ativos): postMessage por referência de janela, BroadcastChannel e localStorage. */
(function (global) {
  'use strict';
  var PREFIXO = 'defesa-online';
  var VERSAO = 1;
  var TIPOS = ['ola', 'ola-resp', 'comando', 'estado', 'pulso', 'eco'];
  var DE = ['palco', 'apoio'];
  var ACOES = ['avancar', 'recuar', 'quadro-seguinte', 'quadro-anterior', 'ir', 'voltar', 'aprofundar',
    'fechar', 'glossario', 'indice', 'mapa', 'destacar', 'tela', 'animacao'];
  var CHAVE_LS = PREFIXO + ':msg';

  function valido(m) {
    return !!m && typeof m === 'object' && m.p === PREFIXO && m.v === VERSAO &&
      typeof m.sessao === 'string' && DE.indexOf(m.de) >= 0 && TIPOS.indexOf(m.tipo) >= 0 &&
      typeof m.seq === 'number' && isFinite(m.seq) && typeof m.t === 'number';
  }

  function criar(opcoes) {
    var de = opcoes.de;
    var aoReceber = opcoes.aoReceber || function () {};
    var sessao = Math.random().toString(36).slice(2) + Date.now().toString(36);
    var seq = 0;
    var ultimo = {};                    // sessao -> último seq aceito
    var janelas = [];                   // referências de janela conhecidas
    var ativos = { pm: false, bc: false, ls: false };
    var bc = null;

    function conhecida(fonte) { return janelas.indexOf(fonte) >= 0; }
    function registrarJanela(w) { if (w && janelas.indexOf(w) < 0) janelas.push(w); }
    if (global.opener && de === 'palco') registrarJanela(global.opener);

    function receber(msg, transporte) {
      if (!valido(msg) || msg.sessao === sessao || msg.de === de) return;
      if ((ultimo[msg.sessao] || 0) >= msg.seq) return;   // duplicada por outro transporte
      ultimo[msg.sessao] = msg.seq;
      ativos[transporte] = true;
      aoReceber(msg, transporte);
    }

    global.addEventListener('message', function (ev) {
      if (!conhecida(ev.source)) return;
      receber(ev.data, 'pm');
    });
    try {
      if (typeof BroadcastChannel === 'function') {
        bc = new BroadcastChannel(PREFIXO);
        bc.onmessage = function (ev) { receber(ev.data, 'bc'); };
      }
    } catch (e) { bc = null; }
    global.addEventListener('storage', function (ev) {
      if (ev.key !== CHAVE_LS || !ev.newValue) return;
      try { receber(JSON.parse(ev.newValue), 'ls'); } catch (e) { /* ignora */ }
    });

    function enviar(tipo, dados) {
      var msg = { p: PREFIXO, v: VERSAO, sessao: sessao, de: de, tipo: tipo, seq: ++seq, t: Date.now(), dados: dados || {} };
      janelas.forEach(function (w) { try { if (w && !w.closed) w.postMessage(msg, '*'); } catch (e) { /* ignora */ } });
      try { if (bc) bc.postMessage(msg); } catch (e) { /* ignora */ }
      try { global.localStorage.setItem(CHAVE_LS, JSON.stringify(msg)); } catch (e) { /* ignora */ }
      return msg;
    }

    return { enviar: enviar, registrarJanela: registrarJanela, sessao: sessao, transportes: function () { return ativos; } };
  }

  global.DefesaProtocolo = { PREFIXO: PREFIXO, VERSAO: VERSAO, TIPOS: TIPOS, ACOES: ACOES, valido: valido, criar: criar };
})(window);
