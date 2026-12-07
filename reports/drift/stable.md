# Rapport de dérive des explications – `stable`

**Statut global : WARNING**

| Indicateur | Valeur |
|---|---|
| Échantillons (réf. / courant) | 800 / 200 |
| PSI SHAP max (variables importantes, part ≥ 5%) | 0.1161 |
| PSI SHAP pondéré par l'importance | 0.0469 |
| PSI SHAP max (toutes variables) | 0.1161 |
| Variables en alerte SHAP (PSI ≥ 0.25) | 0 |
| PSI variables brutes max | 0.0727 |
| PSI des probabilités prédites | 0.0789 |
| Proba. moyenne de défaut (réf. → courant) | 0.3906 → 0.4009 |
| Spearman du classement d'importance SHAP | 0.9938 |
| Top-3 SHAP (réf.) | checking_status, duration, credit_amount |
| Top-3 SHAP (courant) | checking_status, duration, credit_amount |

| Variable | Part d'importance | PSI SHAP | KS SHAP | p-value KS | PSI brute | mean\|SHAP\| réf → courant | Statut |
|---|---|---|---|---|---|---|---|
| purpose | 5.5% | 0.1161 | 0.1125 | 0.03319 | 0.0727 | 0.2136 → 0.2053 | WARNING |
| residence_since | 1.2% | 0.0926 | 0.0762 | 0.30105 | 0.0146 | 0.0481 → 0.0459 | IGNORED |
| savings_status | 8.0% | 0.0904 | 0.0975 | 0.09174 | 0.037 | 0.3104 → 0.3197 | OK |
| existing_credits | 2.2% | 0.0813 | 0.0675 | 0.44823 | 0.0188 | 0.084 → 0.0824 | IGNORED |
| job | 0.7% | 0.0702 | 0.0663 | 0.47213 | 0.0109 | 0.0274 → 0.0262 | IGNORED |
| other_parties | 1.4% | 0.0562 | 0.0375 | 0.97457 | 0.0159 | 0.0544 → 0.0745 | IGNORED |
| property_magnitude | 4.2% | 0.0548 | 0.0675 | 0.44823 | 0.0009 | 0.1647 → 0.1597 | IGNORED |
| installment_rate | 3.4% | 0.0468 | 0.09 | 0.14438 | 0.0241 | 0.1313 → 0.1251 | IGNORED |
| age | 4.0% | 0.0444 | 0.0588 | 0.62619 | 0.0725 | 0.1563 → 0.1429 | IGNORED |
| credit_amount | 10.2% | 0.0438 | 0.05 | 0.80763 | 0.0405 | 0.3954 → 0.3926 | OK |
| checking_status | 18.4% | 0.0406 | 0.05 | 0.80763 | 0.0005 | 0.7129 → 0.694 | OK |
| housing | 3.2% | 0.0373 | 0.0388 | 0.96563 | 0.0002 | 0.1243 → 0.1275 | IGNORED |
| employment | 6.4% | 0.0325 | 0.0413 | 0.94233 | 0.0477 | 0.2499 → 0.2542 | OK |
| duration | 11.9% | 0.0321 | 0.0425 | 0.92792 | 0.0064 | 0.4633 → 0.4652 | OK |
| credit_history | 9.5% | 0.0317 | 0.0575 | 0.65287 | 0.0138 | 0.3668 → 0.3456 | OK |
| other_payment_plans | 5.2% | 0.0155 | 0.0475 | 0.85332 | 0.0021 | 0.2011 → 0.2046 | OK |
| num_dependents | 1.1% | 0.0141 | 0.04 | 0.9549 | 0.005 | 0.044 → 0.0428 | IGNORED |
| own_telephone | 3.4% | 0.0104 | 0.035 | 0.98747 | 0.0005 | 0.13 → 0.1296 | IGNORED |
