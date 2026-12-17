# Plan de soutenance (10 min + 5 min de questions)

Quatre à six diapositives, une partie par lettre de QUID. Chacun explique au moins une décision.
Prévoir des captures : la démonstration doit pouvoir continuer si la connexion tombe.

## 1. Question
- Ce que nous prédisons, pour quelle observation, pour quel usage (scénario).

## 2. Univers
- Ce qu'est une ligne ; ce qui est connu au moment de prédire ; exclusions (`drop_cols`) et pourquoi.
- Le split choisi et ce qu'il suppose sur l'usage.

## 3. Indicateurs
- Métrique et sens ; score de la référence.
- Tableau des expériences : hypothèse, changement, moyenne et écart-type par fold, décision.
- Une expérience conservée, une abandonnée, et ce qu'elles nous ont appris.

## 4. Décision
- Version figée (`journal/decision.json`) : règle de choix, preuve, limite.
- Statut réel de la soumission (créé / accepté / évalué) et score public s'il existe.
- Désaccord éventuel entre validation locale et score public : ce que nous avons vérifié.
- Prochaine expérience que nous ferions.

## Phrase de conclusion
> Nous retenons … parce que notre validation montre … Notre score public est … (ou reste indisponible).
> Notre principale réserve est …

## Questions probables
- Pourquoi ce split ? Quelle fuite avez-vous cherchée ?
- Votre meilleur modèle bat-il la référence sur tous les folds ?
- Avez-vous réglé quelque chose d'après le score public ?
- Que coûte votre modèle à chaque prédiction ?
