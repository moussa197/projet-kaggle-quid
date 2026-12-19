---
marp: true
size: 16:9
style: |
  section {font-family:Arial; color:#15324a; font-size:26px; padding:42px 58px; justify-content:flex-start; background:white}
  h1 {font-size:44px; margin:0 0 15px; color:#15324a}
  h2 {font-size:21px; color:#00766d; margin:0 0 10px}
  p {margin:8px 0 12px}
  strong {color:#00766d}
  section.open {background:#15324a; color:white; justify-content:center; padding:85px}
  section.open h1 {font-size:65px; color:white; max-width:1000px}
  section.open h2 {color:#83dfcf; font-size:26px}
  section.open p {max-width:970px; font-size:31px}
  section.open small {color:#83dfcf}
  .pair {display:flex; align-items:center; gap:28px; margin:12px auto; width:100%}
  .pair img {object-fit:contain; max-width:100%}
  .pair div {flex:1}
  table {font-size:24px; margin:18px 0}
  th {background:#15324a; color:white}
  th,td {padding:10px 24px}
  small {font-size:19px}
---

<!-- _class: open -->

## Q   Question

# Qui inviter en priorité au dépistage du diabète ?

À partir d’un bilan de routine, nous estimons la probabilité d’un diagnostic positif pour chaque profil du test.

<small>Kalil et Moussa, ESEO, ML avancé</small>

<!-- Moussa, 1 min. Nous nous plaçons avant le test de diagnostic. Notre scénario suppose que les informations du bilan sont déjà disponibles. Les profils Kaggle sont synthétiques et aucune utilité médicale réelle n’est démontrée. Source QUID.md, Question. -->

---

## U   Univers

# Quels profils composent le jeu d’entraînement ?

Chaque ligne décrit un bilan synthétique. Les 300 000 profils du test sont sans étiquette.

<div class="pair">
<img width="505" src="../notebooks/figures/08_camembert_diagnostics.png" alt="62,33 % de positifs sur 700 000 profils">
<img width="560" src="../notebooks/figures/09_proportions_categories.png" alt="Composition du train selon six caractéristiques">
</div>

<!-- Kalil, 1 min 30. Le camembert porte sur la cible. À droite, 70,64 % des profils déclarent n’avoir jamais fumé. Ce chiffre décrit la composition du fichier. Aucun manque ni profil répété. Nous avons conservé les 118 tensions à vérifier, dont 70 dans le train. Source notebooks/01_eda.ipynb. -->

---

## U   Univers

# Les écarts entre catégories restent modestes

Dans le train, la proportion de diagnostics positifs varie de **62,29 % à 62,53 %** selon le statut tabagique. Ces proportions ne démontrent aucun lien de causalité.

<div class="pair">
<img width="620" src="../notebooks/figures/07_categories.png" alt="Proportion de diagnostics positifs par modalité">
<img width="480" src="../notebooks/figures/03_variables.png" alt="AUC des dix variables les plus informatives prises séparément">
</div>

<!-- Kalil, 1 min 30. Cette fois le dénominateur est l’effectif de chaque catégorie. L’axe resserré amplifie visuellement les écarts. À droite, l’AUC mesure la qualité du classement. Même dans son sens le plus informatif, aucune variable seule ne dépasse notre seuil d’alerte de 0,95. La date de collecte reste à vérifier. Source notebooks/annexe_validation.ipynb, sections 3 et 6. -->

---

## U   Univers

# Le modèle distingue les deux fichiers

<div class="pair">
<img width="565" src="../notebooks/figures/05_distributions.png" alt="Distributions du train et du test">
<div>
<img width="565" src="../notebooks/figures/04_origine.png" alt="AUC par pli et importance des variables">
<p>Sans identifiant ni diagnostic, LightGBM reconnaît l’origine des profils avec une <strong>AUC de 0,619</strong>.</p>
<p>L’activité physique contribue le plus à cette distinction. Le score local pourrait donc surestimer la performance sur le test.</p>
</div>
</div>

<!-- Kalil, 2 min. Nous avons mélangé les deux fichiers et demandé au modèle de deviner de quel fichier provenait chaque ligne. Les cinq plis donnent des résultats proches. Le hasard donnerait 0,5. Cette expérience mesure le décalage entre fichiers et ne renseigne pas directement sur la prédiction du diabète. Source notebooks/annexe_validation.ipynb, section 4. -->

---

## I   Indicateurs

# Cinq plis pour comparer les modèles à données égales

La ROC AUC mesure la qualité du classement. Elle vaut **0,5** pour un score constant et **1** pour un classement parfait.

<div class="pair">
<div>
<img width="480" src="../notebooks/figures/01_cible.png" alt="Répartition des classes à préserver">
<img width="480" src="../notebooks/figures/02_validation.png" alt="Chaque pli sert une fois à la validation">
</div>
<div>
<img width="550" src="../notebooks/figures/06_identifiant.png" alt="Taux de diagnostics sur vingt tranches d’identifiants">
<p>L’identifiant seul atteint une AUC de 0,49996. Nous l’excluons et conservons la proportion des classes dans chaque pli.</p>
</div>
</div>

<!-- Kalil, 2 min. Les identifiants du test suivent ceux du train, mais le taux ne dérive pas durablement. Nous retenons donc la stratification avec la graine 2026. Chacun des cinq tours évalue 140 000 profils sur lesquels le modèle n’a pas appris. Les 0,5 de la référence sont théoriques. Sources notebooks/annexe_validation.ipynb, sections 1 et 5 et QUID.md, Indicateurs. -->

---

## D   Décision

# Quel effort exige un rappel de 90 % ?

Le rappel mesure la part des profils positifs que nous invitons. Sur les prédictions hors pli de LightGBM, atteindre 90 % de rappel exige d’inviter **81,8 % des profils**.

| Seuil E03 | Profils invités | Rappel | Positifs parmi les invités |
|---:|---:|---:|---:|
| 0,5000 | 73,9 % | 84,0 % | 70,9 % |
| **0,4467** | **81,8 %** | **90,0 %** | **68,6 %** |

Nous choisirons la meilleure AUC moyenne. Nous garderons le modèle plus simple si le gain reste inférieur à l’écart-type entre plis ou si moins de quatre plis sur cinq progressent.

**Le seuil reste provisoire.** Le journal partagé ne confirme encore ni modèle final ni score public.

<!-- Moussa, 2 min. Le seuil plus bas gagne six points de rappel pour 7,9 points d’invitations supplémentaires. La capacité réelle reste inconnue. Nous recalculerons le seuil sur le modèle retenu. Kaggle reçoit les probabilités. Prochain essai proposé par Kalil, ajouter uniquement la différence entre les deux pressions à E03. Sources docs/seuil_E03_provisoire.md et QUID.md, Décision. -->
