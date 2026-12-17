# Results: Armenian Word2Vec (ILUR news corpus)

Training data: 9,943 articles from 7 categories, 98,540 sentences, 1,231,609 tokens after preprocessing (1,343,564 before removing words seen < 5 times).

Vocabulary: 21,975 words. Training time: 2.1 min.

Parameters: skip-gram, negative sampling, vector_size=300, window=5, negative=15, epochs=20, min_count=5, workers=4, seed=42.

Most frequent words: է, և, են, որ, էր, համար, ու, հետ, այս, այդ, իսկ, նաև, դրամ, հհ, հայաստանի.

## Top 5 most similar words

| Word | Neighbours |
|---|---|
| հայաստան | բարգավաճ (0.45), վրաստան (0.45), հանրապետություն (0.44), լյուքսեմբուրգ (0.41), ներկրվել (0.40) |
| երևան | քաղաքի (0.51), սեբաստիա (0.45), թբիլիսի (0.43), էջմիածին (0.43), աճառյան (0.42) |
| ֆուտբոլ | մեսսի (0.58), բասկետբոլ (0.56), աթլետիկա (0.53), ռոնալդու (0.53), ուեյն (0.52) |
| կառավարություն | գործեց (0.46), բիզնեսներ (0.44), մեծամասնություն (0.44), չընտրի (0.43), տրամաբանությամբ (0.43) |
| տնտեսություն | աղքատություն (0.51), տնտեսությունը (0.48), խթանում (0.48), համայնքներ (0.47), արտահանմանը (0.47) |
| անձրև | ամպրոպ (0.78), կարճատև (0.72), սպասվում (0.72), տեղումներ (0.68), կարկուտ (0.68) |
| թատրոն | տիկնիկային (0.65), մալյանի (0.60), թատրոնը (0.54), ակադեմիական (0.51), թատրոնն (0.51) |
| վթար | խողովակների (0.69), բռնկումով (0.68), բռնկմամբ (0.68), փլուզում (0.65), խողովակին (0.65) |

## Example analogies

| Question | Top 3 answers |
|---|---|
| երևան : հայաստան = թբիլիսի : ? | կմեկնեն (0.43), ներկրվել (0.42), ուղևորվող (0.41) |
| տղամարդ : կին = թագավոր : ? | լեռ (0.49), մրցակիցն (0.46), մաքգրեգորը (0.46) |
| լավ : ավելի = վատ : ? | քան (0.43), սովորականից (0.35), վաղ (0.35) |

## Analogy test (word_analogy_task_hy.txt)

Overall accuracy on the questions whose 4 words are all in the vocabulary: **1.1%**.

| Section | Correct | Answered | Accuracy |
|---|---|---|---|
| capital-common-countries | 0 | 30 | 0.0% |
| capital-world | 0 | 39 | 0.0% |
| currency | 1 | 28 | 3.6% |
| city-in-state | 1 | 30 | 3.3% |
| family | 6 | 72 | 8.3% |
| gram1-adjective-to-adverb | 0 | 156 | 0.0% |
| gram2-opposite | 0 | 272 | 0.0% |
| gram3-superlative | 4 | 156 | 2.6% |
| gram4-present-participle | 0 | 110 | 0.0% |
| gram5-nationality-adjective | 4 | 451 | 0.9% |
| gram6-past-tense | 0 | 12 | 0.0% |
| gram7-plural | 1 | 72 | 1.4% |
| gram8-plural-verbs | 0 | 90 | 0.0% |
| Total accuracy | 17 | 1518 | 1.1% |
