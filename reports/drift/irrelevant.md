# Rapport de dérive des explications – `irrelevant`

**Statut global : WARNING**

| Indicateur | Valeur |
|---|---|
| Échantillons (réf. / courant) | 800 / 200 |
| PSI SHAP max (variables importantes, part ≥ 5%) | 0.1752 |
| PSI SHAP pondéré par l'importance | 0.1777 |
| PSI SHAP max (toutes variables) | 1.7789 |
| Variables en alerte SHAP (PSI ≥ 0.25) | 0 |
| PSI variables brutes max | 2.6817 |
| PSI des probabilités prédites | 0.0761 |
| Proba. moyenne de défaut (réf. → courant) | 0.3906 → 0.3965 |
| Spearman du classement d'importance SHAP | 0.9525 |
| Top-3 SHAP (réf.) | checking_status, duration, credit_amount |
| Top-3 SHAP (courant) | checking_status, duration, credit_amount |

| Variable | Part d'importance | PSI SHAP | KS SHAP | p-value KS | PSI brute | mean\|SHAP\| réf → courant | Statut |
|---|---|---|---|---|---|---|---|
| existing_credits | 2.2% | 1.7789 | 0.55 | 0.0 | 1.6417 | 0.084 → 0.1382 | IGNORED |
| own_telephone | 3.4% | 1.6325 | 0.5337 | 0.0 | 1.09 | 0.13 → 0.2364 | IGNORED |
| num_dependents | 1.1% | 1.5074 | 0.5625 | 0.0 | 2.6817 | 0.044 → 0.0568 | IGNORED |
| job | 0.7% | 0.1847 | 0.1113 | 0.03633 | 0.0109 | 0.0274 → 0.0306 | IGNORED |
| purpose | 5.5% | 0.1752 | 0.1175 | 0.0229 | 0.0727 | 0.2136 → 0.2009 | WARNING |
| installment_rate | 3.4% | 0.1423 | 0.1125 | 0.03319 | 0.0241 | 0.1313 → 0.1034 | IGNORED |
| savings_status | 8.0% | 0.1267 | 0.125 | 0.01273 | 0.037 | 0.3104 → 0.3301 | WARNING |
| checking_status | 18.4% | 0.0812 | 0.065 | 0.49665 | 0.0005 | 0.7129 → 0.677 | OK |
| other_parties | 1.4% | 0.0747 | 0.055 | 0.70606 | 0.0159 | 0.0544 → 0.0733 | IGNORED |
| employment | 6.4% | 0.0681 | 0.035 | 0.98747 | 0.0477 | 0.2499 → 0.2512 | OK |
| residence_since | 1.2% | 0.0648 | 0.0637 | 0.52173 | 0.0146 | 0.0481 → 0.0473 | IGNORED |
| credit_history | 9.5% | 0.0606 | 0.095 | 0.10714 | 0.0138 | 0.3668 → 0.3497 | OK |
| credit_amount | 10.2% | 0.0412 | 0.0438 | 0.91172 | 0.0405 | 0.3954 → 0.3937 | OK |
| age | 4.0% | 0.0402 | 0.0638 | 0.52173 | 0.0725 | 0.1563 → 0.1442 | IGNORED |
| property_magnitude | 4.2% | 0.0387 | 0.075 | 0.31978 | 0.0009 | 0.1647 → 0.165 | IGNORED |
| duration | 11.9% | 0.0364 | 0.0425 | 0.92792 | 0.0064 | 0.4633 → 0.4605 | OK |
| other_payment_plans | 5.2% | 0.0343 | 0.0537 | 0.7323 | 0.0021 | 0.2011 → 0.2086 | OK |
| housing | 3.2% | 0.0259 | 0.0538 | 0.7323 | 0.0002 | 0.1243 → 0.118 | IGNORED |
