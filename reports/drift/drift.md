# Rapport de dérive des explications – `drift`

**Statut global : ALERT**

| Indicateur | Valeur |
|---|---|
| Échantillons (réf. / courant) | 800 / 200 |
| PSI SHAP max (variables importantes, part ≥ 5%) | 3.3551 |
| PSI SHAP pondéré par l'importance | 0.7546 |
| PSI SHAP max (toutes variables) | 3.3551 |
| Variables en alerte SHAP (PSI ≥ 0.25) | 3 |
| PSI variables brutes max | 3.1406 |
| PSI des probabilités prédites | 0.7906 |
| Proba. moyenne de défaut (réf. → courant) | 0.3906 → 0.6231 |
| Spearman du classement d'importance SHAP | 0.9835 |
| Top-3 SHAP (réf.) | checking_status, duration, credit_amount |
| Top-3 SHAP (courant) | checking_status, credit_amount, duration |

| Variable | Part d'importance | PSI SHAP | KS SHAP | p-value KS | PSI brute | mean\|SHAP\| réf → courant | Statut |
|---|---|---|---|---|---|---|---|
| duration | 11.9% | 3.3551 | 0.5225 | 0.0 | 3.1406 | 0.4633 → 0.3891 | ALERT |
| savings_status | 8.0% | 1.9159 | 0.4913 | 0.0 | 0.2966 | 0.3104 → 0.338 | ALERT |
| property_magnitude | 4.2% | 0.6314 | 0.1913 | 1e-05 | 0.0009 | 0.1647 → 0.142 | IGNORED |
| checking_status | 18.4% | 0.443 | 0.3025 | 0.0 | 0.4141 | 0.7129 → 0.7195 | ALERT |
| installment_rate | 3.4% | 0.4163 | 0.2175 | 0.0 | 0.0241 | 0.1313 → 0.1619 | IGNORED |
| other_parties | 1.4% | 0.357 | 0.2338 | 0.0 | 0.0159 | 0.0544 → 0.08 | IGNORED |
| num_dependents | 1.1% | 0.3405 | 0.21 | 0.0 | 0.005 | 0.044 → 0.0291 | IGNORED |
| own_telephone | 3.4% | 0.3024 | 0.1212 | 0.01715 | 0.0005 | 0.13 → 0.1016 | IGNORED |
| other_payment_plans | 5.2% | 0.228 | 0.2 | 0.0 | 0.0021 | 0.2011 → 0.1815 | WARNING |
| job | 0.7% | 0.1628 | 0.1412 | 0.00314 | 0.0109 | 0.0274 → 0.0234 | IGNORED |
| purpose | 5.5% | 0.1521 | 0.085 | 0.1914 | 0.0727 | 0.2136 → 0.174 | WARNING |
| credit_amount | 10.2% | 0.1503 | 0.1287 | 0.00936 | 0.7417 | 0.3954 → 0.4369 | WARNING |
| employment | 6.4% | 0.1425 | 0.0787 | 0.26594 | 0.0477 | 0.2499 → 0.2303 | WARNING |
| residence_since | 1.2% | 0.1218 | 0.1588 | 0.00057 | 0.0146 | 0.0481 → 0.044 | IGNORED |
| age | 4.0% | 0.0915 | 0.0925 | 0.12463 | 0.0725 | 0.1563 → 0.1594 | IGNORED |
| existing_credits | 2.2% | 0.0755 | 0.0675 | 0.44823 | 0.0188 | 0.084 → 0.0816 | IGNORED |
| credit_history | 9.5% | 0.0533 | 0.0775 | 0.28311 | 0.0138 | 0.3668 → 0.3291 | OK |
| housing | 3.2% | 0.04 | 0.0788 | 0.26594 | 0.0002 | 0.1243 → 0.1256 | IGNORED |
