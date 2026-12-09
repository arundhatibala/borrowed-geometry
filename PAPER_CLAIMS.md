# Revised claim, results and limitations (draft, 2026-12-08)

Draft text for the paper. Every number is from the scored runs recorded in `METHODOLOGY.md`. Items in [brackets] need filling or checking.

## Claim

In multilingual LLMs, removing a higher-resource relative's direction often degrades English-to-X translation into the lower-resource language much more than the reverse. This appears in three language families and three models, but its size varies widely by pair and model, and we do not yet know why.

## Results

We tested nine higher-lower pairs, each in both directions: Spanish-Galician, Spanish-Catalan, Catalan-Galician, Dutch-Afrikaans, German-Afrikaans, German-Dutch, Russian-Belarusian, Ukrainian-Belarusian and Russian-Ukrainian.

We remove a related language's direction from the last-token hidden state at four late blocks during English-to-X translation, at strengths α from 0.2 to 1.0, on 2,000 held-out sentences, in Llama-3.1-8B, Apertus-8B and Qwen3-8B. Our primary measure is the change in COMET-Kiwi from the same model's unablated output over all sentences, paired by sentence. For each pair we test the difference between the two directions with a sign-flip permutation test, Holm-corrected within the family group (six Romance and Germanic pairs; three Slavic pairs).

At α = 1.0 the lower-resource language is damaged significantly more in 22 of 27 pair-model cases, by 0.1 COMET-Kiwi points or more in 11 of them. Four cases show no difference and one is reversed.

| Higher / lower | Llama | Apertus | Qwen |
|---|---|---|---|
| Spanish / Galician | -0.00 / -0.06 | -0.00 / -0.12 | -0.14 / -0.42 |
| Spanish / Catalan | -0.00 / -0.02 | -0.00 / -0.04 | -0.00 / -0.18 |
| Catalan / Galician | -0.01 / -0.00 (n.s.) | -0.00 / -0.00 (n.s.) | -0.11 / -0.01 (reversed) |
| Dutch / Afrikaans | -0.01 / -0.40 | 0.00 / -0.28 | -0.05 / -0.49 |
| German / Afrikaans | -0.00 / -0.01 | -0.00 / -0.01 | -0.00 / -0.03 |
| German / Dutch | -0.00 / -0.00 (n.s.) | -0.00 / -0.00 (n.s.) | -0.00 / -0.01 |
| Russian / Belarusian | -0.01 / -0.16 | -0.01 / -0.06 | -0.00 / -0.21 |
| Ukrainian / Belarusian | -0.03 / -0.32 | -0.00 / -0.02 | -0.03 / -0.17 |
| Russian / Ukrainian | -0.02 / -0.06 | -0.00 / -0.01 | -0.00 / -0.36 |

Each cell is change in the higher-resource language / change in the lower-resource language.

A random direction receiving the same amount does much less harm to the lower-resource language in the large cases (at most 0.06, except Afrikaans in Qwen, 0.12).

Order of testing, to be stated in the paper: the first four Romance and Germanic pairs were planned together; Spanish-Catalan and German-Dutch were completed and the Slavic family run afterwards, each with predictions written before the runs. The Slavic prediction (the lower-resource language is hurt more) held for Russian-Belarusian and Ukrainian-Belarusian in all three models. A second prediction, that the closest relative (by direction cosine) shows the larger asymmetry, failed: Ukrainian is closer to Belarusian in all three models, yet removing Russian does more in two. We predicted that Dutch would suffer when German is removed; it does not.

The loss is partly a loss of the target language. At α = 1.0, between 25% and 90% of Afrikaans outputs leave Afrikaans, almost all for English; Galician outputs leave mainly in Qwen. In Slavic, Llama and Qwen outputs often leave Cyrillic: 98% of Llama's Belarusian outputs are in Latin script with Ukrainian removed, and 89% of Qwen's with Russian removed. Apertus does this in at most 1.3% of cases.

The lower-resource language often lies further along its relative than the reverse, but not always. At α = 0.2 the removed share is 1.3 to 3.9 times larger in the lower-resource language for Spanish-Galician, Spanish-Catalan and Dutch-Afrikaans in all three models, but in Apertus it is smaller for all three Slavic pairs, although the damage asymmetry is still there. For Spanish-Galician and Dutch-Afrikaans we also compare the two directions at an equal removed amount, interpolating between strengths: the lower-resource language is still damaged more (corrected p < 0.001), by 0.02 against less than 0.01 and 0.27 against 0.01 in Llama, and 0.42 against 0.10 and 0.47 against 0.05 in Qwen. In Apertus the remaining difference is small (0.008 and 0.005). This comparison was specified after an informal look at the results and was not run for the other pairs.

## Limitations

**Specificity of the removed direction.** We do not show that only the relative's direction can cause this damage. Removing other-family language directions is harmless, but those directions hold three to six times less of the activation. When we instead force the same amount along them, Galician and Afrikaans are damaged about as much as by removing the relative, and Dutch is damaged too. That intervention is not a removal (it pushes past zero along the other language's axis), so the two controls bracket the question without settling it. We therefore claim an asymmetry in what removal does, not a unique causal route through the relative. This check was run on the Romance and Germanic pairs only.

**Prediction.** Relatedness (direction cosine) and resource gap improved the fit to the observed effects but not the prediction of held-out directions or languages. With six languages we make no predictive claim.

**Scope.** Three European language families, nine languages, three 8B models. The amount-matched, equal-amount and LLM-judge checks do not cover Slavic. In a fourth model, Gemma 3 12B, the differences run the same way but are tiny (0.006 and 0.011 at α = 1.0, though significant), and the same procedure removed about ten times less of its activation. We do not count it as evidence either way.

**Design choices.** The layer window and its width were fixed after the layer-selection results were known, and the selection uses projections, so projections at those layers are not independent evidence. Apertus has a single block in the second layer setting, where its effects are small.

**Measurement.** COMET-Kiwi is a reference-free estimate, with no human evaluation. fastText confuses Galician with Portuguese and Spanish. The LLM check of language mixing (Gemma 3 12B) made visible errors and has not been validated by hand.

## Do not write

- "Low-resource languages borrow the geometry of high-resource ones" as an established mechanism.
- "Only the related language's direction matters."
- "The damage can be predicted from relatedness and resource gap."
- "Gemma shows no asymmetry because its quality gap is small."
- "Removing a higher-resource relative always hurts more than the reverse." Catalan/Galician in Qwen goes the other way.
- "The effect belongs to the closest relative." The Slavic test of this failed.
- "Lower-resource languages always lie further along their relative." Not in Apertus for Slavic.
- Numbers from the "stayed in the target language" subset as headline results; the plan calls that subset diagnostic.

## To do before submission

- [Name the sentence corpus and its licence.]
- [Hand-label a sample of outputs for language and mixing.]
- [State as a limitation that the neutral continuation prompts were not checked by speakers.]
- [Decide whether the title keeps "Borrowed Geometry"; as a name it suggests the mechanism the controls do not settle.]
- [Arditi et al. reference, remaining placeholders, anonymised title.]
