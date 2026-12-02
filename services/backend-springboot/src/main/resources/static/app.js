'use strict';
/* Interface OliveSmart : appelle uniquement l'API Spring Boot (/api/...). */

const etat = { modele: null, exploitation: null, parcelle: null, analyse: null, resultats: null, minuteur: null, carte: null, couche: null,
  categories: new Set(['alerte', 'non_alerte', 'non_evaluable', 'suspendu']) };
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const LIBELLES = { alerte: 'Alerte', non_alerte: 'Pas d\'alerte', non_evaluable: 'Non évaluable', suspendu: 'Suspendu (lot)' };
const DECISIONS = {
  alerte_forte: 'alerte forte', alerte_a_verifier: 'alerte à vérifier', pas_d_alerte: 'pas d\'alerte',
  image_non_exploitable: 'image non exploitable (G1)', changement_radiometrique_global: 'changement radiométrique (G2)',
  recalage_a_verifier: 'recalage à vérifier (G5)', lot_suspendu: 'lot suspendu (G4)',
};

async function api(url, options = {}) {
  const r = await fetch(url, options);
  const txt = await r.text();
  const corps = txt ? JSON.parse(txt) : null;
  if (!r.ok) throw new Error(corps && corps.message ? `${corps.code} : ${corps.message}` : `HTTP ${r.status}`);
  return corps;
}
const json = (methode, url, corps) => api(url, { method: methode, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corps) });

function message(texte, erreur = false) {
  const m = $('#message');
  m.textContent = texte; m.className = erreur ? 'erreur' : ''; m.style.display = 'block';
  clearTimeout(message.t); message.t = setTimeout(() => (m.style.display = 'none'), erreur ? 9000 : 3500);
}
const garde = (f) => async (...a) => { try { await f(...a); } catch (e) { message(e.message, true); } };
const date = (d) => (d ? new Date(d).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' }) : '');

// ---------------------------------------------------------------- service d'inférence
async function etatInference() {
  const p = $('#etat-inference');
  try {
    const e = await api('/api/inference/etat');
    const ok = e.joignable && e.sante && e.sante.modele_charge;
    if (ok) etat.modele = e.modele;
    p.className = 'pastille ' + (ok ? 'ok' : 'ko');
    p.textContent = ok ? `inférence prête · seuil ${Number(e.modele.seuil).toFixed(3)}` : 'service d\'inférence indisponible';
    p.title = ok ? `modèle ${e.modele.nom} · sha256 ${String(e.modele.checkpoint_sha256).slice(0, 12)}…` : (e.erreur || '');
  } catch (err) { p.className = 'pastille ko'; p.textContent = 'API indisponible'; }
}

// ---------------------------------------------------------------- exploitations et parcelles
async function chargerExploitations() {
  const liste = await api('/api/exploitations');
  $('#liste-exploitations').innerHTML = liste.map((e) =>
    `<li data-id="${e.id}" class="${etat.exploitation && etat.exploitation.id === e.id ? 'actif' : ''}">
       <span>${esc(e.nom)} <span class="meta">${esc(e.region || '')}</span></span><span class="meta">${e.nbParcelles} parc.</span></li>`).join('')
    || '<li class="meta">Aucune exploitation.</li>';
}

async function choisirExploitation(id) {
  etat.exploitation = await api(`/api/exploitations/${id}`);
  $('#bloc-parcelles').hidden = false;
  $('#nom-exploitation').textContent = etat.exploitation.nom;
  await chargerExploitations();
  await chargerParcelles();
}

async function chargerParcelles() {
  const liste = await api(`/api/exploitations/${etat.exploitation.id}/parcelles`);
  $('#liste-parcelles').innerHTML = liste.map((p) =>
    `<li data-id="${p.id}" class="${etat.parcelle && etat.parcelle.id === p.id ? 'actif' : ''}">
       <span>${esc(p.nom)}</span><span class="meta">${p.nbOliviers} arbres · ${p.nbAnalyses} anal.</span></li>`).join('')
    || '<li class="meta">Aucune parcelle.</li>';
}

async function choisirParcelle(id) {
  etat.parcelle = await api(`/api/parcelles/${id}`);
  etat.analyse = null;
  $('#zone-parcelle').hidden = false; $('#vide').hidden = true; $('#bloc-resultats').hidden = true;
  $('#titre-parcelle').textContent = `${etat.parcelle.exploitationNom} › ${etat.parcelle.nom}`;
  $('#nb-oliviers').textContent = `(${etat.parcelle.nbOliviers} importés)`;
  await Promise.all([chargerParcelles(), chargerImages(), chargerAnalyses()]);
}

async function rafraichirParcelle() {
  etat.parcelle = await api(`/api/parcelles/${etat.parcelle.id}`);
  $('#nb-oliviers').textContent = `(${etat.parcelle.nbOliviers} importés)`;
  await chargerParcelles();
}

// ---------------------------------------------------------------- images
async function chargerImages() {
  const imgs = await api(`/api/parcelles/${etat.parcelle.id}/images`);
  $('#liste-images').innerHTML = imgs.map((i) =>
    `<li><span>${esc(i.dateAcquisition || 'date ?')} · ${esc(i.nomOriginal)}</span><span class="meta">${esc(i.origine === 'REFERENCE' ? 'référencée' : 'importée')}</span></li>`).join('')
    || '<li class="meta">Aucune image.</li>';
  const options = imgs.map((i) => `<option value="${i.id}">${esc(i.dateAcquisition || '?')} — ${esc(i.nomOriginal)}</option>`).join('');
  const av = $('#form-analyse [name=imageAvantId]'), ap = $('#form-analyse [name=imageApresId]');
  av.innerHTML = options; ap.innerHTML = options;
  if (imgs.length > 1) ap.selectedIndex = imgs.length - 1;
}

// ---------------------------------------------------------------- analyses
async function chargerAnalyses() {
  const liste = await api(`/api/parcelles/${etat.parcelle.id}/analyses`);
  $('#table-analyses tbody').innerHTML = liste.map((a) => {
    const lot = a.statutLot ? `<span class="lot ${a.statutLot}">${a.statutLot === 'SUSPENDU' ? 'SUSPENDU' : 'accepté'}</span>` : '';
    const alertes = a.statut !== 'TERMINEE' ? '' : (a.decisionsExploitables ? `${a.nbAlertes} (${a.nbAlertesFortes} fortes)` : '<span class="lot SUSPENDU">non validées</span>');
    const action = a.statut === 'ECHEC' ? `<button class="secondaire" data-relancer="${a.id}">Relancer</button>` : '';
    return `<tr data-id="${a.id}" class="${etat.analyse && etat.analyse.id === a.id ? 'actif' : ''}">
      <td>${a.id}</td><td>${date(a.creeLe)}</td>
      <td>${esc(a.imageAvant.dateAcquisition || '?')} → ${esc(a.imageApres.dateAcquisition || '?')}${a.corrigerRecalage ? ' · recalage corrigé' : ''}</td>
      <td><span class="statut ${a.statut}">${a.statut}</span><div class="meta">${esc(a.statut === 'ECHEC' ? a.erreurType : a.etape || '')}</div></td>
      <td>${lot}</td><td>${a.nbArbresAnalyses ?? a.nbArbresEnvoyes ?? ''}</td><td>${alertes}</td><td>${a.nbNonEvaluables ?? ''}</td><td>${action}</td></tr>`;
  }).join('') || '<tr><td colspan="9" class="meta">Aucune analyse pour cette parcelle.</td></tr>';
  const enCours = liste.some((a) => a.statut === 'SOUMISE' || a.statut === 'EN_COURS');
  clearTimeout(etat.minuteur);
  if (enCours) etat.minuteur = setTimeout(garde(suivre), 3000);
  return liste;
}

async function suivre() {
  if (!etat.parcelle) return;
  const avant = etat.analyse && etat.analyse.statut;
  await chargerAnalyses();
  if (etat.analyse) {
    const a = await api(`/api/analyses/${etat.analyse.id}`);
    if (a.statut !== avant) await afficherAnalyse(a.id);
  }
}

async function afficherAnalyse(id) {
  const a = await api(`/api/analyses/${id}`);
  etat.analyse = a;
  document.querySelectorAll('#table-analyses tbody tr').forEach((tr) => tr.classList.toggle('actif', Number(tr.dataset.id) === id));
  $('#bloc-resultats').hidden = false;
  $('#titre-resultats').textContent = `Analyse #${a.id} — ${a.imageAvant.dateAcquisition || '?'} → ${a.imageApres.dateAcquisition || '?'}`;
  const b = $('#bandeau-lot');
  if (a.statut === 'ECHEC') {
    b.innerHTML = `<div class="bandeau echec"><b>Échec (${esc(a.erreurType)})</b> — ${esc(a.erreurMessage)}</div>`;
  } else if (a.statut !== 'TERMINEE') {
    b.innerHTML = `<div class="bandeau">Analyse ${esc(a.statut)} : ${esc(a.etape || '')}. Mise à jour automatique…</div>`;
  } else if (a.statutLot === 'SUSPENDU') {
    b.innerHTML = `<div class="bandeau suspendu"><b>Lot suspendu par le garde-fou G4 — aucune décision n'est validée.</b><br>${esc(a.messageLot)}
      <br><span class="meta">Les scores sont affichés à titre indicatif seulement. Une vérification humaine des images (recalage, saison, nuages)
      est nécessaire avant toute interprétation.</span></div>`;
  } else {
    b.innerHTML = `<div class="bandeau accepte"><b>Lot accepté par les garde-fous.</b> ${esc(a.messageLot || '')}
      <br><span class="meta">${esc(a.avertissement)}</span></div>`;
  }
  const r = a.resume || {};
  const bande = r.bande_incertitude_G3 ? `${Number(r.bande_incertitude_G3[0]).toFixed(3)} – ${Number(r.bande_incertitude_G3[1]).toFixed(3)}` : '–';
  $('#details-analyse').innerHTML = a.statut !== 'TERMINEE' ? '' : `
    <span>Seuil d'alerte : <b>${a.seuil != null ? a.seuil.toFixed(6) : '–'}</b></span>
    <span>Bande d'incertitude G3 : <b>${bande}</b></span>
    <span>Taux d'alerte du lot : <b>${a.tauxAlerteLot != null ? (100 * a.tauxAlerteLot).toFixed(1) + ' %' : '–'}</b>
      ${plageG4()}</span>
    <span>Arbres analysés : <b>${a.nbArbresAnalyses}</b> / ${a.nbArbresEnvoyes}</span>
    <span>Modèle : <b>${esc(String(a.modeleSha256 || '').slice(0, 12))}…</b></span>`;
  if (a.statut === 'TERMINEE') {
    etat.resultats = await api(`/api/analyses/${id}/resultats`);
    dessinerResultats();
  } else {
    etat.resultats = null;
    $('#filtres').innerHTML = ''; $('#table-arbres tbody').innerHTML = '';
    if (etat.couche) etat.couche.clearLayers();
  }
}

function plageG4() {
  const g = etat.modele && etat.modele.garde_fous && etat.modele.garde_fous.G4_taux_alerte_lot;
  return g ? `(plage acceptée par G4 : ${(100 * g[0]).toFixed(1)}–${(100 * g[1]).toFixed(1)} %)` : '';
}

function couleur(cat) {
  return { alerte: '#c0392b', non_alerte: '#2e7d32', non_evaluable: '#8a8f86', suspendu: '#b7791f' }[cat];
}

function gardeFous(t) {
  return ['g1', 'g2', 'g5'].map((g) => `<span class="gf ${t[g] ? 'on' : ''}" title="${g.toUpperCase()} ${t[g] ? 'déclenché' : 'non déclenché'}">${g.toUpperCase()}</span>`).join('')
    + (t.recalageVerifiable ? '' : '<span class="gf" title="recalage non vérifiable (texture insuffisante)">G5?</span>');
}

function dessinerResultats() {
  const res = etat.resultats;
  $('#filtres').innerHTML = Object.entries(res.parCategorie).filter(([, n]) => n > 0).map(([c, n]) =>
    `<label><input type="checkbox" data-cat="${c}" ${etat.categories.has(c) ? 'checked' : ''}> <span class="point c-${c}"></span> ${LIBELLES[c]} (${n})</label>`).join('');
  const visibles = res.arbres.filter((t) => etat.categories.has(t.categorie));
  $('#table-arbres tbody').innerHTML = visibles.slice(0, 1500).map((t) => `
    <tr data-lat="${t.latitude}" data-lon="${t.longitude}"><td><span class="point c-${t.categorie}"></span> ${esc(t.identifiant)}</td>
    <td>${t.score.toFixed(3)}</td>
    <td>${esc(DECISIONS[t.decision] || t.decision)}${res.decisionsExploitables ? '' : `<div class="meta">hors G4 (non validé) : ${esc(DECISIONS[t.decisionHorsG4] || t.decisionHorsG4)}</div>`}</td>
    <td>${gardeFous(t)}</td></tr>`).join('')
    + (visibles.length > 1500 ? `<tr><td colspan="4" class="meta">… ${visibles.length - 1500} arbres de plus (voir la carte)</td></tr>` : '');

  if (!etat.carte) {
    etat.carte = L.map('carte', { preferCanvas: true });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 20, maxNativeZoom: 19, attribution: '© OpenStreetMap' }).addTo(etat.carte);
    etat.couche = L.layerGroup().addTo(etat.carte);
  }
  etat.couche.clearLayers();
  const points = [];
  for (const t of visibles) {
    const m = L.circleMarker([t.latitude, t.longitude], { radius: t.categorie === 'alerte' ? 6 : 4, color: couleur(t.categorie),
      fillColor: couleur(t.categorie), fillOpacity: 0.85, weight: 1 });
    m.bindPopup(`<b>Arbre ${esc(t.identifiant)}</b><br>Score : ${t.score.toFixed(3)} (seuil ${res.seuil.toFixed(3)})<br>
      Décision : ${esc(DECISIONS[t.decision] || t.decision)}<br>${res.decisionsExploitables ? '' : `<i>Hors G4, non validé : ${esc(DECISIONS[t.decisionHorsG4] || t.decisionHorsG4)}</i><br>`}
      G1 ${t.g1 ? '⚠' : '—'} · G2 ${t.g2 ? '⚠' : '—'} · G5 ${t.g5 ? '⚠' : '—'} · décalage ${t.decalagePx.toFixed(2)} px<br>
      <small>Disparition apparente de couronne, pas un diagnostic. À vérifier sur le terrain.</small>`);
    m.addTo(etat.couche);
    points.push([t.latitude, t.longitude]);
  }
  setTimeout(() => {
    etat.carte.invalidateSize();
    if (points.length) etat.carte.fitBounds(points, { padding: [20, 20], maxZoom: 18 });
  }, 50);
}

// ---------------------------------------------------------------- événements
$('#liste-exploitations').addEventListener('click', garde(async (e) => {
  const li = e.target.closest('li[data-id]'); if (li) await choisirExploitation(Number(li.dataset.id));
}));
$('#liste-parcelles').addEventListener('click', garde(async (e) => {
  const li = e.target.closest('li[data-id]'); if (li) await choisirParcelle(Number(li.dataset.id));
}));
$('#form-exploitation').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const ex = await json('POST', '/api/exploitations', { nom: f.get('nom'), region: f.get('region') || null });
  e.target.reset(); message('Exploitation créée.');
  await choisirExploitation(ex.id);
}));
$('#form-parcelle').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const p = await json('POST', `/api/exploitations/${etat.exploitation.id}/parcelles`,
    { nom: f.get('nom'), surfaceHa: f.get('surfaceHa') ? Number(f.get('surfaceHa')) : null });
  e.target.reset(); message('Parcelle créée.');
  await choisirParcelle(p.id);
}));
$('#form-oliviers').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const b = await api(`/api/parcelles/${etat.parcelle.id}/oliviers/import`, { method: 'POST', body: new FormData(e.target) });
  e.target.reset();
  message(`${b.importes} arbres importés (${b.doublonsIgnores} doublons ignorés), ${b.totalParcelle} au total.`);
  await rafraichirParcelle();
}));
$('#form-image').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const btn = e.target.querySelector('button'); btn.disabled = true;
  try {
    await api(`/api/parcelles/${etat.parcelle.id}/images`, { method: 'POST', body: new FormData(e.target) });
    e.target.reset(); message('Image importée.'); await chargerImages();
  } finally { btn.disabled = false; }
}));
$('#form-image-ref').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  await json('POST', `/api/parcelles/${etat.parcelle.id}/images/reference`,
    { chemin: f.get('chemin'), dateAcquisition: f.get('dateAcquisition'), capteur: f.get('capteur') || null });
  e.target.reset(); message('Image référencée.'); await chargerImages();
}));
$('#form-analyse').addEventListener('submit', garde(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const a = await json('POST', `/api/parcelles/${etat.parcelle.id}/analyses`, {
    imageAvantId: Number(f.get('imageAvantId')), imageApresId: Number(f.get('imageApresId')), corrigerRecalage: f.get('corrigerRecalage') === 'on' });
  message(a.statut === 'ECHEC' ? `Analyse #${a.id} en échec : ${a.erreurMessage}` : `Analyse #${a.id} soumise.`, a.statut === 'ECHEC');
  await chargerAnalyses(); await rafraichirParcelle(); await afficherAnalyse(a.id);
}));
$('#table-analyses').addEventListener('click', garde(async (e) => {
  const rel = e.target.closest('[data-relancer]');
  if (rel) { e.stopPropagation(); await api(`/api/analyses/${rel.dataset.relancer}/relancer`, { method: 'POST' }); message('Analyse relancée.');
    await chargerAnalyses(); await afficherAnalyse(Number(rel.dataset.relancer)); return; }
  const tr = e.target.closest('tr[data-id]'); if (tr) await afficherAnalyse(Number(tr.dataset.id));
}));
$('#filtres').addEventListener('change', (e) => {
  const c = e.target.dataset.cat; if (!c) return;
  if (e.target.checked) etat.categories.add(c); else etat.categories.delete(c);
  dessinerResultats();
});
$('#table-arbres').addEventListener('click', (e) => {
  const tr = e.target.closest('tr[data-lat]'); if (tr && etat.carte) etat.carte.setView([Number(tr.dataset.lat), Number(tr.dataset.lon)], 19);
});

garde(chargerExploitations)();
etatInference(); setInterval(etatInference, 30000);
