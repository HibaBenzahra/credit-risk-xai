# Rapport de dérive des explications – `logs`

**Statut global : ALERT**

| Indicateur | Valeur |
|---|---|
| Échantillons (réf. / courant) | 800 / 201 |
| PSI SHAP max (variables importantes, part ≥ 5%) | 1.2799 |
| PSI SHAP pondéré par l'importance | 0.3811 |
| PSI SHAP max (toutes variables) | 1.2799 |
| Variables en alerte SHAP (PSI ≥ 0.25) | 3 |
| PSI variables brutes max | 1.593 |
| PSI des probabilités prédites | 0.5176 |
| Proba. moyenne de défaut (réf. → courant) | 0.3906 → 0.5499 |
| Spearman du classement d'importance SHAP | 0.9649 |
| Top-3 SHAP (réf.) | checking_status, duration, credit_amount |
| Top-3 SHAP (courant) | checking_status, credit_amount, savings_status |

| Variable | Part d'importance | PSI SHAP | KS SHAP | p-value KS | PSI brute | mean\|SHAP\| réf → courant | Statut |
|---|---|---|---|---|---|---|---|
| duration | 11.9% | 1.2799 | 0.3656 | 0.0 | 1.593 | 0.4633 → 0.3294 | ALERT |
| savings_status | 8.0% | 0.8506 | 0.3243 | 0.0 | 0.1842 | 0.3104 → 0.3782 | ALERT |
| property_magnitude | 4.2% | 0.4876 | 0.2016 | 0.0 | 0.0058 | 0.1647 → 0.1353 | IGNORED |
| checking_status | 18.4% | 0.3769 | 0.2249 | 0.0 | 0.252 | 0.7129 → 0.6877 | ALERT |
| installment_rate | 3.4% | 0.3542 | 0.2049 | 0.0 | 0.0746 | 0.1313 → 0.1456 | IGNORED |
| num_dependents | 1.1% | 0.1889 | 0.1739 | 0.0001 | 0.0009 | 0.044 → 0.0337 | IGNORED |
| job | 0.7% | 0.1668 | 0.1687 | 0.00018 | 0.0551 | 0.0274 → 0.0235 | IGNORED |
| other_payment_plans | 5.2% | 0.1523 | 0.1688 | 0.00018 | 0.001 | 0.2011 → 0.1912 | WARNING |
| other_parties | 1.4% | 0.1513 | 0.1517 | 0.00107 | 0.0774 | 0.0544 → 0.0956 | IGNORED |
| housing | 3.2% | 0.1309 | 0.0926 | 0.11836 | 0.0036 | 0.1243 → 0.1355 | IGNORED |
| credit_amount | 10.2% | 0.1131 | 0.0916 | 0.12541 | 0.4393 | 0.3954 → 0.4163 | WARNING |
| age | 4.0% | 0.113 | 0.0552 | 0.68695 | 0.1481 | 0.1563 → 0.1462 | IGNORED |
| residence_since | 1.2% | 0.107 | 0.1068 | 0.04684 | 0.0289 | 0.0481 → 0.0513 | IGNORED |
| credit_history | 9.5% | 0.1043 | 0.1068 | 0.04711 | 0.0398 | 0.3668 → 0.3361 | WARNING |
| employment | 6.4% | 0.0903 | 0.0961 | 0.09531 | 0.0999 | 0.2499 → 0.2495 | OK |
| purpose | 5.5% | 0.0849 | 0.0794 | 0.24762 | 0.1065 | 0.2136 → 0.1904 | OK |
| own_telephone | 3.4% | 0.0543 | 0.0847 | 0.18649 | 0.0011 | 0.13 → 0.1227 | IGNORED |
| existing_credits | 2.2% | 0.045 | 0.0607 | 0.57004 | 0.0264 | 0.084 → 0.0834 | IGNORED |
