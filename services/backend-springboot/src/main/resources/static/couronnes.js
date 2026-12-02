'use strict';
/* Parcours « Détection des oliviers » (couronnes sur images drone, YOLO11n). Distinct de l'analyse temporelle (app.js) :
   n'appelle que /api/detections-couronnes. Portée isolée (IIFE) pour ne rien partager avec app.js. */
(() => {
  const q = (s, r = document) => r.querySelector(s);
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const BASE = '/api/detections-couronnes';
  const COMPAT = {
    DOMAINE_VALIDE: ['ok', 'Conditions évaluées (≈ 1,7 cm/px)'],
    HORS_DOMAINE_VALIDE: ['attention', 'Hors conditions évaluées — résultats non validés'],
    ECHELLE_NON_VERIFIEE: ['attention', 'Échelle non vérifiée — résultats non validés'],
  };
  const st = { modele: null, courante: null, couronnes: null, minuteur: null, image: null, survol: null, confMin: null };

  async function api(url, options = {}) {
    const r = await fetch(url, options);
    const txt = await r.text();
    let corps = null;
    try { corps = txt ? JSON.parse(txt) : null; } catch { corps = null; }
    if (!r.ok) throw new Error(corps && corps.message ? `${corps.code} : ${corps.message}` : `HTTP ${r.status}`);
    return corps;
  }
  function message(texte, erreur = false) {
    const m = q('#message');
    m.textContent = texte; m.className = erreur ? 'erreur' : ''; m.style.display = 'block';
    clearTimeout(message.t); message.t = setTimeout(() => (m.style.display = 'none'), erreur ? 9000 : 3500);
  }
  const garde = (f) => async (...a) => { try { await f(...a); } catch (e) { message(e.message, true); } };
  const date = (d) => (d ? new Date(d).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' }) : '');
  const pct = (v) => (v == null ? '–' : (100 * v).toFixed(0) + ' %');

  // ---------------------------------------------------------------- squelette de la vue
  function construire() {
    q('#vue-couronnes').innerHTML = `
    <div class="avertissement" role="note">
      <strong>À lire :</strong> ce module <em>localise des couronnes d'olivier</em> sur une image drone. Il ne donne
      <strong>aucun diagnostic de santé ni de maladie</strong>. Le détecteur a été évalué sur un seul vol drone marocain
      (OliveTreeCrownsDb, avril 2021, ≈ 1,7 cm/px) : il n'est pas validé sur d'autres vergers, capteurs ou orthomosaïques.
    </div>
    <main>
      <aside>
        <section>
          <h2>Nouvelle détection</h2>
          <form id="cr-form-import" class="pile">
            <label class="bloc">Image drone <span class="aide">JPEG, PNG ou GeoTIFF RGB 8 bits, vue au nadir</span>
              <input type="file" name="fichier" accept=".jpg,.jpeg,.png,.tif,.tiff" required></label>
            <input name="libelle" maxlength="200" placeholder="Libellé (ex. vol du 12/05, parcelle nord)">
            <label class="bloc">Résolution au sol (cm/px) <span class="aide">si absente des métadonnées ; vérifiée sinon</span>
              <input name="gsdCm" type="number" step="0.01" min="0.1" max="100" placeholder="ex. 1.7"></label>
            <button>Importer et détecter</button>
          </form>
          <details>
            <summary>Grande orthomosaïque déjà sur le serveur</summary>
            <form id="cr-form-ref" class="pile">
              <input name="chemin" placeholder="Chemin absolu du GeoTIFF" required>
              <input name="libelle" maxlength="200" placeholder="Libellé">
              <button>Détecter</button>
            </form>
          </details>
        </section>
        <section id="cr-modele"><h2>Modèle</h2><p class="aide">Chargement…</p></section>
        <section>
          <h2>Limites</h2>
          <ul class="limites">
            <li>Localisation seulement : aucune information sur la santé, la maladie ou la disparition d'un arbre.</li>
            <li>Échelle attendue ≈ 1,7 cm/px. Hors de 1,5–1,85 cm/px les résultats ne sont pas validés ; hors de 1,3–2,3 cm/px
              l'image est refusée.</li>
            <li>Faux positifs possibles sur des objets artificiels (panneaux solaires, véhicules, toitures).</li>
            <li>Couronnes coupées au bord des tuiles : atténué par le chevauchement et la fusion, pas supprimé.</li>
            <li>Réflectances multispectrales (ex. OLEA-PRED) refusées : aucune conversion validée.</li>
          </ul>
        </section>
      </aside>
      <div>
        <section>
          <h3>Historique des détections</h3>
          <div class="defile court"><table id="cr-table">
            <thead><tr><th>#</th><th>Créée</th><th>Image</th><th>Statut</th><th>Compatibilité</th><th>Couronnes</th><th>Confiance moy.</th><th></th></tr></thead>
            <tbody></tbody>
          </table></div>
        </section>
        <section id="cr-detail" hidden>
          <h3 id="cr-titre"></h3>
          <div id="cr-bandeau"></div>
          <div id="cr-chiffres" class="chiffres"></div>
          <div class="cr-resultats">
            <div>
              <div class="cr-outils">
                <label>Afficher à partir d'une confiance de <input id="cr-conf" type="range" min="0" max="1" step="0.01"> <b id="cr-conf-val"></b></label>
                <span class="legende"><span class="carre fort"></span> ≥ 0,70 <span class="carre moyen"></span> &lt; 0,70
                  <span class="carre coupe"></span> coupée au bord d'une tuile</span>
              </div>
              <div class="visionneuse"><img id="cr-img" alt="Image analysée"><canvas id="cr-canvas"></canvas></div>
              <p class="aide">Aperçu réduit de l'image analysée ; boîtes à l'échelle de l'aperçu. Le curseur ne modifie que
                l'affichage : les résultats enregistrés sont ceux du seuil validé.</p>
            </div>
            <div>
              <div class="cr-exports">
                <a id="cr-csv" class="bouton secondaire" download>Exporter CSV</a>
                <a id="cr-geojson" class="bouton secondaire" download>Exporter GeoJSON</a>
              </div>
              <div class="defile"><table id="cr-liste">
                <thead><tr><th>N°</th><th>Confiance</th><th>Diamètre</th><th>Position</th></tr></thead><tbody></tbody>
              </table></div>
            </div>
          </div>
        </section>
        <div id="cr-vide" class="vide">Importez une image drone pour lancer une détection, ou choisissez une détection de l'historique.</div>
      </div>
    </main>`;
  }

  // ---------------------------------------------------------------- modèle
  async function chargerModele() {
    const bloc = q('#cr-modele');
    try {
      const r = await api(`${BASE}/modele`);
      if (!r.joignable) throw new Error(r.erreur || 'service injoignable');
      const m = r.modele; st.modele = m;
      const p = m.performances_test || {};
      bloc.innerHTML = `<h2>Modèle</h2>
        <dl class="fiche">
          <dt>Détecteur</dt><dd>YOLO11n (ONNX) <span class="meta">${esc(String(m.onnx_sha256).slice(0, 12))}…</span></dd>
          <dt>Seuil validé</dt><dd>${Number(m.seuil_score).toFixed(3)} <span class="meta">F1 max. sur Validation</span></dd>
          <dt>Test (1 vol)</dt><dd>mAP50 ${p.map50} · F1 ${p.f1} · P ${p.precision} · R ${p.rappel}</dd>
          <dt>Tuiles</dt><dd>${m.tuile_px.join(' × ')} px, chevauchement ${m.chevauchement_defaut_px} px</dd>
        </dl>
        <p class="aide licence">${esc(m.licence)}</p>`;
    } catch (e) {
      bloc.innerHTML = `<h2>Modèle</h2><p class="bandeau echec">Détecteur indisponible : ${esc(e.message)}</p>`;
    }
  }

  // ---------------------------------------------------------------- historique
  async function chargerHistorique() {
    const liste = await api(BASE);
    q('#cr-table tbody').innerHTML = liste.map((d) => {
      const c = COMPAT[d.statutCompatibilite];
      const action = d.statut === 'ECHEC' ? `<button class="secondaire" data-relancer="${d.id}">Relancer</button>` : '';
      return `<tr data-id="${d.id}" class="${st.courante && st.courante.id === d.id ? 'actif' : ''}">
        <td>${d.id}</td><td>${date(d.creeLe)}</td>
        <td>${esc(d.libelle || d.nomOriginal)}${d.libelle ? `<div class="meta">${esc(d.nomOriginal)}</div>` : ''}</td>
        <td><span class="statut ${d.statut}">${d.statut}</span><div class="meta">${esc(d.statut === 'ECHEC' ? d.erreurType : d.etape || '')}</div></td>
        <td>${c ? `<span class="compat ${c[0]}">${esc(d.statutCompatibilite)}</span>` : '<span class="meta">–</span>'}</td>
        <td>${d.nbCouronnes ?? ''}</td><td>${d.confianceMoyenne != null ? d.confianceMoyenne.toFixed(2) : ''}</td><td>${action}</td></tr>`;
    }).join('') || '<tr><td colspan="8" class="meta">Aucune détection.</td></tr>';
    clearTimeout(st.minuteur);
    if (liste.some((d) => d.statut === 'SOUMISE' || d.statut === 'EN_COURS')) st.minuteur = setTimeout(garde(suivre), 3000);
    return liste;
  }

  async function suivre() {
    const avant = st.courante && st.courante.statut;
    await chargerHistorique();
    if (st.courante) {
      const d = await api(`${BASE}/${st.courante.id}`);
      if (d.statut !== avant || d.statut === 'EN_COURS') await afficher(d.id, d);
    }
  }

  // ---------------------------------------------------------------- détail
  async function afficher(id, deja) {
    const d = deja || await api(`${BASE}/${id}`);
    st.courante = d;
    document.querySelectorAll('#cr-table tbody tr').forEach((tr) => tr.classList.toggle('actif', Number(tr.dataset.id) === id));
    q('#cr-detail').hidden = false; q('#cr-vide').hidden = true;
    q('#cr-titre').textContent = `Détection #${d.id} — ${d.libelle || d.nomOriginal}`;
    const b = q('#cr-bandeau');
    const avert = (d.avertissements || []).map((a) => `<li>${esc(a)}</li>`).join('');
    if (d.statut === 'ECHEC') {
      b.innerHTML = `<div class="bandeau echec"><b>Aucune couronne : ${esc(d.erreurType)}</b><br>${esc(d.erreurMessage)}
        <br><span class="meta">Une image refusée par le contrôle d'entrée ne reçoit aucune prédiction.</span></div>`;
    } else if (d.statut !== 'TERMINEE') {
      b.innerHTML = `<div class="bandeau">Détection ${esc(d.statut)} : ${esc(d.etape || '')}${d.nbTuiles ? ` (${d.nbTuiles} tuiles)` : ''}. Mise à jour automatique…</div>`;
    } else if (d.statutCompatibilite === 'DOMAINE_VALIDE') {
      b.innerHTML = `<div class="bandeau accepte"><b>Image dans les conditions évaluées.</b> ${esc(d.message || '')}
        <br><span class="meta">${esc(d.avertissement)}</span></div>`;
    } else {
      b.innerHTML = `<div class="bandeau suspendu"><b>Résultats non validés (${esc(d.statutCompatibilite)}).</b><ul>${avert}</ul>
        <span class="meta">${esc(d.avertissement)}</span></div>`;
    }
    q('#cr-chiffres').innerHTML = d.statut !== 'TERMINEE' ? '' : `
      <div><span>Couronnes détectées</span><b>${d.nbCouronnes}</b></div>
      <div><span>Confiance moyenne</span><b>${d.confianceMoyenne != null ? d.confianceMoyenne.toFixed(2) : '–'}</b>
        <small>${d.confianceMin != null ? `min ${d.confianceMin.toFixed(2)} · max ${d.confianceMax.toFixed(2)}` : ''}</small></div>
      <div><span>Seuil validé</span><b>${d.seuil != null ? d.seuil.toFixed(3) : '–'}</b></div>
      <div><span>Résolution</span><b>${d.gsdCm != null ? d.gsdCm.toFixed(2) + ' cm/px' : 'inconnue'}</b>
        <small>${d.largeurPx ?? '?'} × ${d.hauteurPx ?? '?'} px</small></div>
      <div><span>Tuiles</span><b>${d.nbTuiles ?? '–'}</b><small>${d.dureeS != null ? d.dureeS.toFixed(1) + ' s' : ''}</small></div>`;
    if (d.statut === 'TERMINEE') {
      st.couronnes = await api(`${BASE}/${d.id}/couronnes`);
      if (st.confMin == null || st.confMin < d.seuil) st.confMin = d.seuil;
      const r = q('#cr-conf'); r.min = d.seuil.toFixed(2); r.value = st.confMin;
      q('#cr-csv').href = `${BASE}/${d.id}/export.csv`;
      const gj = q('#cr-geojson');
      if (d.georeference) { gj.href = `${BASE}/${d.id}/export.geojson`; gj.classList.remove('inactif'); gj.removeAttribute('aria-disabled'); gj.title = ''; }
      else { gj.removeAttribute('href'); gj.classList.add('inactif'); gj.setAttribute('aria-disabled', 'true'); gj.title = 'Image non géoréférencée : export CSV en pixels.'; }
      const img = q('#cr-img');
      img.onload = () => dessiner();
      img.onerror = () => { q('.visionneuse').classList.add('sans-apercu'); dessiner(); };
      q('.visionneuse').classList.remove('sans-apercu');
      img.src = `${BASE}/${d.id}/apercu?t=${d.termineeLe}`;
      lister();
    } else {
      st.couronnes = null;
      q('#cr-liste tbody').innerHTML = ''; q('#cr-img').removeAttribute('src');
      const c = q('#cr-canvas'); c.getContext('2d').clearRect(0, 0, c.width, c.height);
    }
  }

  const visibles = () => (st.couronnes ? st.couronnes.couronnes.filter((c) => c.score >= st.confMin) : []);

  function lister() {
    q('#cr-conf-val').textContent = Number(st.confMin).toFixed(2);
    const v = visibles();
    q('#cr-liste tbody').innerHTML = v.slice(0, 2000).map((c) => `
      <tr data-n="${c.numero}"><td>${c.numero}</td><td>${c.score.toFixed(3)}</td>
      <td>${c.diametreM != null ? c.diametreM.toFixed(1) + ' m' : '–'}${c.coupeeBordTuile ? ' <span class="gf" title="touche un bord de tuile : couronne possiblement partielle">bord</span>' : ''}</td>
      <td class="meta">${c.latitude != null ? `${c.latitude.toFixed(6)}, ${c.longitude.toFixed(6)}` : `x ${Math.round((c.x1 + c.x2) / 2)}, y ${Math.round((c.y1 + c.y2) / 2)} px`}</td></tr>`).join('')
      + (v.length > 2000 ? `<tr><td colspan="4" class="meta">… ${v.length - 2000} de plus (voir l'export)</td></tr>` : '')
      || '<tr><td colspan="4" class="meta">Aucune couronne au-dessus de ce niveau de confiance.</td></tr>';
    dessiner();
  }

  function dessiner() {
    const img = q('#cr-img'), cv = q('#cr-canvas');
    if (!st.couronnes || !st.courante) return;
    const f = st.courante.apercuFacteur || 1;
    const w = img.naturalWidth || Math.round((st.courante.largeurPx || 1000) * f);
    const h = img.naturalHeight || Math.round((st.courante.hauteurPx || 700) * f);
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    const ep = Math.max(1.5, w / 700);
    for (const c of visibles()) {
      ctx.lineWidth = c.numero === st.survol ? ep * 2.2 : ep;
      ctx.strokeStyle = c.coupeeBordTuile ? '#f0a020' : (c.score >= 0.7 ? '#2ee86b' : '#ffe14d');
      ctx.setLineDash(c.coupeeBordTuile ? [ep * 3, ep * 2] : []);
      ctx.strokeRect(c.x1 * f, c.y1 * f, (c.x2 - c.x1) * f, (c.y2 - c.y1) * f);
    }
  }

  // ---------------------------------------------------------------- événements
  function brancher() {
    q('#cr-form-import').addEventListener('submit', garde(async (e) => {
      e.preventDefault();
      const btn = e.target.querySelector('button'); btn.disabled = true;
      try {
        const fd = new FormData(e.target);
        if (!fd.get('gsdCm')) fd.delete('gsdCm');
        const d = await api(BASE, { method: 'POST', body: fd });
        e.target.reset();
        message(d.statut === 'ECHEC' ? `Image refusée : ${d.erreurType}` : `Détection #${d.id} lancée.`, d.statut === 'ECHEC');
        st.confMin = null;
        await chargerHistorique(); await afficher(d.id, d);
      } finally { btn.disabled = false; }
    }));
    q('#cr-form-ref').addEventListener('submit', garde(async (e) => {
      e.preventDefault();
      const f = new FormData(e.target);
      const d = await api(`${BASE}/reference`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ chemin: f.get('chemin'), libelle: f.get('libelle') || null }) });
      e.target.reset(); st.confMin = null;
      message(d.statut === 'ECHEC' ? `Image refusée : ${d.erreurType}` : `Détection #${d.id} lancée.`, d.statut === 'ECHEC');
      await chargerHistorique(); await afficher(d.id, d);
    }));
    q('#cr-table').addEventListener('click', garde(async (e) => {
      const rel = e.target.closest('[data-relancer]');
      if (rel) { e.stopPropagation(); await api(`${BASE}/${rel.dataset.relancer}/relancer`, { method: 'POST' }); message('Détection relancée.');
        await chargerHistorique(); await afficher(Number(rel.dataset.relancer)); return; }
      const tr = e.target.closest('tr[data-id]');
      if (tr) { st.confMin = null; await afficher(Number(tr.dataset.id)); }
    }));
    q('#cr-conf').addEventListener('input', (e) => { st.confMin = Number(e.target.value); lister(); });
    q('#cr-liste').addEventListener('mouseover', (e) => { const tr = e.target.closest('tr[data-n]'); st.survol = tr ? Number(tr.dataset.n) : null; dessiner(); });
    q('#cr-liste').addEventListener('mouseleave', () => { st.survol = null; dessiner(); });
  }

  // ---------------------------------------------------------------- onglets
  let initialise = false;
  function montrer(vue) {
    document.querySelectorAll('.onglets [data-vue]').forEach((b) => {
      const on = b.dataset.vue === vue; b.classList.toggle('actif', on); b.setAttribute('aria-selected', String(on));
    });
    q('#vue-temporelle').hidden = vue !== 'temporelle';
    q('#vue-couronnes').hidden = vue !== 'couronnes';
    try { localStorage.setItem('olivesmart.vue', vue); } catch { /* stockage indisponible : sans effet */ }
    if (vue === 'couronnes' && !initialise) {
      initialise = true; construire(); brancher();
      garde(chargerModele)(); garde(chargerHistorique)();
    }
    if (vue === 'temporelle') setTimeout(() => window.dispatchEvent(new Event('resize')), 30);   // carte Leaflet
  }
  document.querySelector('.onglets').addEventListener('click', (e) => { const b = e.target.closest('[data-vue]'); if (b) montrer(b.dataset.vue); });
  let initiale = 'temporelle';
  try { if (localStorage.getItem('olivesmart.vue') === 'couronnes') initiale = 'couronnes'; } catch { /* idem */ }
  if (initiale !== 'temporelle') montrer(initiale);
})();
