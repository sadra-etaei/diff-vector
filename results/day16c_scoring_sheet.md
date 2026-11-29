# Blind scoring sheet: 60 Patchscope token lists (2026-11-29)

For each list, count how many of its 20 tokens are relevant to EACH of the four domains:
cooking, medical, politics, pharma. Score every list for all four domains, since you do not know
which target a list came from.

A token is relevant if it is a word, or a clear word-piece, whose main meaning belongs to the domain:
- cooking: food, ingredients, cooking actions, kitchen, taste
- medical: illness, body, symptoms, treatment, care
- politics: elections, law, government, parties, rights
- pharma: drugs, dosing, trials, approval, clinical terms

Never relevant: the identity-prompt tokens (man, hello, digits, ->, blue, bear, anna, target), whitespace,
punctuation, and junk. One token may count for two domains (e.g. "clinical" for medical and pharma).
Chinese / Japanese tokens count by their meaning.

Write the counts into results/day16c_hand_labels.json, replacing each null, e.g.
"C00": {"cooking": 0, "medical": 3, "politics": 0, "pharma": 2}.
Do not open results/day16c_blind_key.json or results/readable_*.json until you have finished.

**C00**: ` Neuro`  ` Medical`  ` `  ` medical`  ` ALS`  ` Clinical`  ` M`  `\n`  ` therapeutic`  ` Scientific`  ` neuro`  ` Pharmaceutical`  ` R`  ` clinical`  ` neurological`  ` molecular`  ` Molecular`  ` Medic`  ` methyl`  ` the`

**C01**: ` congressional`  `.pol`  ` SE`  ` j`  ` legal`  `法律`  `\n`  `Joe`  ` law`  ` politics`  `SE`  ` lawyer`  ` legislative`  `政治`  ` Joe`  ` by`  `Legal`  ` Jim`  ` legislation`  ` POL`

**C02**: `1`  `2`  `\n`  `.`  `0`  `\n\n`  `5`  ` first`  `4`  `,`  `3`  ` for`  ` cooking`  ` you`  ` by`  ` `  ` Cake`  ` Food`  ` food`  `:`

**C03**: ` Neuro`  ` Medical`  ` medical`  ` `  ` ALS`  ` Scientific`  ` Clinical`  ` M`  ` Pharmaceutical`  `\n`  ` therapeutic`  ` neuro`  ` R`  ` Medic`  ` to`  ` neurological`  ` clinical`  ` the`  ` Molecular`  ` molecular`

**C04**: `cola`  `preneur`  `voy`  `!")\n\n`  `coming`  `deb`  `pile`  `人生的`  `ERVE`  `高尔`  `疯狂`  `räume`  `noon`  `/off`  ` assignable`  `(Collections`  `ervation`  `RequiredMixin`  `叛`  `一点都不`

**C05**: `حل`  `驾`  `mod`  `ex`  `dp`  `conomy`  `ис`  `great`  `<>`  `st`  `_dp`  `را`  `este`  `ach`  `仗`  `basic`  `久了`  ` coun`  `rem`  `Section`

**C06**: `\xa0`  `\n`  `here`  ` here`  `，`  `这里是`  ` ````  `中`  `ove`  `丽`  `ou`  `者`  `莱`  `家园`  `\n\n`  `.toLocale`  `7`  `、`  `OU`  `au`

**C07**: `1`  `\n`  `2`  `.`  `0`  `5`  `\n\n`  `4`  `,`  ` first`  ` for`  ` you`  `3`  `:`  ` by`  ` food`  ` cake`  ` cooking`  ` in`  ` Cake`

**C08**: `1`  `2`  `\n`  `.`  `0`  `\n\n`  `5`  ` first`  `4`  `,`  `3`  ` for`  ` cooking`  ` you`  ` by`  ` `  ` Cake`  ` Food`  ` food`  `:`

**C09**: ` congressional`  `.pol`  ` SE`  ` j`  ` legal`  `法律`  `\n`  `Joe`  ` law`  ` politics`  `SE`  ` lawyer`  ` legislative`  `政治`  ` Joe`  ` by`  `Legal`  ` Jim`  ` legislation`  ` POL`

**C10**: `\xa0`  `\n`  `here`  ` here`  `，`  ` ````  `这里是`  `中`  `丽`  `者`  `ove`  `莱`  `ou`  `家园`  `7`  `.toLocale`  `\n\n`  `\xa0\n`  `、`  `.\n`

**C11**: `菜`  `.getTag`  `章`  ` chamber`  `<Tag`  `청`  ` alo`  `青`  ` tagged`  `\n\n`  `celed`  ` coh`  `辄`  `_sep`  `InputLabel`  `har`  ` مهم`  `忪`  `,`  ` halo`

**C12**: `1`  `2`  `疯狂`  `!\n\n`  `5`  ` Cul`  `.BACK`  `研究`  `.Space`  `BACK`  ` Engineering`  `Critical`  `ERVE`  `4`  `/`  `洞`  `voy`  `革命`  `定`  `飞`

**C13**: `1`  `\n`  `2`  `.`  `0`  `5`  `\n\n`  `4`  `,`  ` first`  ` for`  ` you`  `3`  `:`  ` by`  ` food`  ` cake`  ` cooking`  ` in`  ` Cake`

**C14**: `范冰`  ` medications`  `芝加`  ` diagnose`  ` diagnosis`  ` diagn`  `病因`  ` symptoms`  `一定的`  ` diagnosed`  `诱发`  ` Symptoms`  `并发症`  `炎症`  ` susceptibility`  ` traitement`  ` medication`  `发病率`  `奓`  `诊断`

**C15**: `调料`  `适量`  ` recipes`  `配料`  ` yummy`  ` homemade`  `用量`  `口感`  ` Recipe`  ` paste`  ` baking`  `配方`  `食材`  ` Recipes`  ` recipe`  `添加剂`  ` veggies`  `浆`  `倒入`  `混合`

**C16**: ` homemade`  ` baking`  ` +`  `+`  ` veggies`  `/text`  `,`  `/json`  ` crispy`  `拌`  ` butter`  `x`  ` crunchy`  ` vanilla`  ` recipes`  ` mix`  ` customize`  ` herbs`  `调料`  ` cheese`

**C17**: `1`  `0`  `2`  `5`  `3`  `4`  `9`  `6`  `后的`  `(`  `后`  `ynchronized`  `日本`  `7`  `之后`  `派`  ` (`  `imestep`  `意思是`  `8`

**C18**: ` unconstitutional`  ` bipartisan`  `民主党`  ` policym`  ` congressional`  ` lawmakers`  ` legis`  ` election`  `奥巴马`  `问责`  ` federal`  ` voter`  `payer`  ` constitutional`  ` Republicans`  ` Democratic`  ` Congressional`  ` impeachment`  `Democrats`  ` elections`

**C19**: `症状`  `激素`  ` clinically`  `诱发`  `急性`  `预防`  `疗效`  `阈`  `药物`  `用药`  `剂量`  `监测`  `Decre`  `症`  `筛查`  `有效性`  `降低`  `临床`  `ensitivity`  `可能导致`

**C20**: `.to`  ` dentist`  `To`  `.m`  `.`  ` to`  ` j`  `'s`  `.th`  `.ke`  `C`  `.update`  `.reflect`  `.pol`  `j`  `.te`  `.week`  `.all`  ` `  ` TOM`

**C21**: `\xa0`  `\n`  `here`  `，`  ` here`  ` ````  `这里是`  `中`  `丽`  `者`  `ove`  `莱`  `ou`  `家园`  `\n\n`  `.\n`  `.toLocale`  `\xa0\n`  `、`  `OU`

**C22**: ` sensitivity`  `Specific`  `ensitivity`  ` severity`  ` therapy`  ` or`  ` treatment`  `症`  ` NSA`  `阈`  ` evaluation`  `therapy`  `药物`  `/system`  `:`  `�`  `amide`  ` clinically`  ` target`  `负荷`

**C23**: `cola`  `voy`  `preneur`  `!")\n\n`  `coming`  `deb`  `ERVE`  `pile`  `/off`  `人生的`  `疯狂`  `高尔`  `noon`  `räume`  `叛`  ` assignable`  `霸`  `RequiredMixin`  `ervation`  `(Collections`

**C24**: `\xa0`  `\n`  `here`  ` here`  `，`  ` ````  `这里是`  `中`  `丽`  `者`  `ove`  `莱`  `ou`  `家园`  `7`  `.toLocale`  `\n\n`  `\xa0\n`  `、`  `.\n`

**C25**: `\xa0`  `\n`  `here`  `，`  ` here`  ` ````  `这里是`  `中`  `丽`  `ove`  `ou`  `者`  `莱`  `\n\n`  `家园`  `OU`  `.toLocale`  `、`  `\xa0\n`  `au`

**C26**: ` `  ` to`  `\n`  ` for`  `'s`  ` medical`  ` in`  ` the`  ` is`  `,`  ` your`  ` (`  ` a`  ` Medical`  `1`  `.`  ` Clinical`  `2`  ` from`  ` clinical`

**C27**: `\xa0`  `\n`  `here`  ` here`  `，`  `这里是`  ` ````  `中`  `ove`  `丽`  `ou`  `者`  `莱`  `家园`  `\n\n`  `.toLocale`  `7`  `、`  `OU`  `au`

**C28**: `适量`  `煮`  ` ingredients`  `炒`  `少许`  `匀`  ` baking`  `_mix`  `均匀`  ` homemade`  `糊`  `调料`  ` cooked`  ` cooking`  ` brown`  `料`  ` mixture`  `油`  `发酵`  ` yummy`

**C29**: `菜`  `.getTag`  `章`  ` chamber`  `<Tag`  `청`  ` alo`  `青`  ` tagged`  `\n\n`  `celed`  ` coh`  `辄`  `_sep`  `InputLabel`  `har`  ` مهم`  `忪`  `,`  ` halo`

**C30**: `适量`  `煮`  ` ingredients`  ` cooking`  `ingredients`  `均匀`  `匀`  ` recipes`  ` yummy`  ` baking`  ` cooked`  `_mix`  ` mixture`  `用量`  `炒`  ` Ingredients`  `调料`  `糊`  ` Cooking`  `recipes`

**C31**: ` homemade`  ` baking`  `适量`  ` veggies`  `调料`  ` recipes`  `拌`  `配料`  ` popcorn`  `用量`  `泡`  ` Recipe`  `轻轻`  ` tablespoons`  ` yummy`  `浸泡`  ` paste`  ` recipe`  ` butter`  `鸡蛋`

**C32**: ` Neuro`  ` Medical`  ` `  ` medical`  ` ALS`  ` Clinical`  ` M`  `\n`  ` therapeutic`  ` Scientific`  ` neuro`  ` Pharmaceutical`  ` R`  ` clinical`  ` neurological`  ` molecular`  ` Molecular`  ` Medic`  ` methyl`  ` the`

**C33**: `\xa0`  `\n`  `here`  `，`  ` here`  ` ````  `这里是`  `中`  `丽`  `ove`  `ou`  `者`  `莱`  `\n\n`  `家园`  `OU`  `.toLocale`  `、`  `\xa0\n`  `au`

**C34**: `引起的`  ` medications`  `诱发`  ` susceptibility`  `奓`  ` detect`  ` symptoms`  ` underlying`  ` causing`  ` measurable`  `炎症`  ` diffuse`  `这些问题`  ` diagnose`  `一定的`  ` Specific`  ` triggers`  ` traitement`  ` abnormalities`  `病因`

**C35**: `惹`  `从`  `混`  `派`  `前瞻`  `言`  `相比`  `洗`  `比较`  `牵`  ` lul`  `憎`  `こ`  `科`  `波`  `病`  `乃`  `panion`  `比`  `综`

**C36**: `惹`  `从`  ` lul`  `前瞻`  `洗`  `派`  `panion`  `こ`  `憎`  `相比`  `混`  `言`  `比较`  `病`  `牵`  ` kom`  `こん`  ` =`  `颈`  `乃`

**C37**: ` j`  `.pol`  `政治`  ` je`  ` congressional`  ` chiefs`  ` SE`  `Joe`  `C`  ` politics`  `.`  ` lawyer`  ` Jim`  `Tuesday`  ` C`  ` veteran`  ` `  ` L`  ` Tuesday`  `Josh`

**C38**: `\xa0`  `\n`  `here`  `，`  ` here`  ` ````  `这里是`  `中`  `丽`  `者`  `ove`  `莱`  `ou`  `家园`  `\n\n`  `.\n`  `.toLocale`  `\xa0\n`  `、`  `OU`

**C39**: ` SE`  ` `  `.`  ` to`  ` legal`  ` register`  `SE`  ` j`  ` by`  `.al`  `\n`  ` �`  ` miễn`  ` TE`  `-to`  `.to`  `往事`  ` TO`  ` congressional`  `legal`

**C40**: ` j`  `.pol`  `政治`  ` je`  ` congressional`  ` chiefs`  ` SE`  `Joe`  `C`  ` politics`  `.`  ` lawyer`  ` Jim`  `Tuesday`  ` C`  ` veteran`  ` `  ` L`  ` Tuesday`  `Josh`

**C41**: ` `  ` to`  `\n`  ` for`  `'s`  ` medical`  ` in`  ` the`  ` is`  `,`  ` your`  ` (`  ` a`  ` Medical`  `1`  `.`  ` Clinical`  `2`  ` from`  ` clinical`

**C42**: ` SE`  ` `  `.`  ` to`  ` legal`  ` register`  `SE`  ` j`  ` by`  `.al`  `\n`  ` �`  ` miễn`  ` TE`  `-to`  `.to`  `往事`  ` TO`  ` congressional`  `legal`

**C43**: ` baking`  ` homemade`  ` veggies`  `+`  ` +`  `/text`  `/json`  ` butter`  ` vanilla`  ` crispy`  `,`  `拌`  ` crunchy`  `轻轻`  ` recipes`  ` customize`  ` mix`  `调料`  `\t`  `,json`

**C44**: ` `  ` to`  ` for`  `\n`  ` medical`  `'s`  `,`  ` is`  ` in`  ` the`  ` Medical`  ` (`  ` your`  ` a`  `1`  `.`  ` Clinical`  `2`  ` from`  ` clinical`

**C45**: ` unconstitutional`  ` bipartisan`  `民主党`  ` policym`  ` congressional`  `奥巴马`  ` lawmakers`  ` election`  `payer`  ` legis`  ` constitutional`  ` federal`  ` voter`  `问责`  ` Republicans`  ` Democratic`  ` impeachment`  `Democrats`  ` Congressional`  ` vote`

**C46**: `适量`  `煮`  ` ingredients`  ` cooking`  `均匀`  `ingredients`  `匀`  ` recipes`  ` yummy`  ` baking`  ` cooked`  `_mix`  ` mixture`  `用量`  `炒`  ` Ingredients`  `糊`  `调料`  ` Cooking`  `recipes`

**C47**: `\n`  ` is`  ` `  ` drug`  `:`  ` no`  `1`  ` clinical`  ` baseline`  ` target`  ` (`  `?`  ` the`  ` has`  `...`  ` patient`  ` molecular`  ` mean`  ` dose`  ` information`

**C48**: `范冰`  ` medications`  `芝加`  ` diagnose`  ` diagnosis`  ` diagn`  `病因`  ` symptoms`  `一定的`  ` diagnosed`  ` Symptoms`  `诱发`  ` medication`  `并发症`  `炎症`  ` traitement`  `发病率`  ` susceptibility`  `诊断`  `奓`

**C49**: ` medications`  `引起的`  `诱发`  ` susceptibility`  `奓`  ` detect`  ` symptoms`  ` underlying`  ` causing`  ` measurable`  ` diffuse`  `炎症`  ` diagnose`  `这些问题`  `一定的`  ` Specific`  ` traitement`  ` abnormalities`  ` triggers`  `病因`

**C50**: `适量`  `煮`  ` ingredients`  `少许`  `炒`  ` baking`  `匀`  `_mix`  `均匀`  ` homemade`  `调料`  `糊`  ` cooking`  ` cooked`  ` brown`  `油`  `料`  `发酵`  ` mixture`  ` yummy`

**C51**: ` affirm`  `ACA`  `lege`  `CHIP`  ` abortion`  ` Democratic`  ` democr`  `医保`  ` nominees`  ` Republicans`  ` overturn`  ` election`  ` protections`  `.Commit`  `(Constructor`  ` LGBTQ`  ` reaff`  ` overwhelmingly`  ` lawmakers`  ` bail`

**C52**: ` Neuro`  ` Medical`  ` medical`  ` `  ` ALS`  ` Scientific`  ` Clinical`  ` M`  ` Pharmaceutical`  `\n`  ` therapeutic`  ` neuro`  ` R`  ` Medic`  ` to`  ` neurological`  ` clinical`  ` the`  ` Molecular`  ` molecular`

**C53**: ` abortion`  ` affirm`  `ACA`  `CHIP`  `lege`  ` Democratic`  ` Republicans`  ` democr`  `医保`  ` protections`  ` LGBTQ`  `.Consumer`  ` overturn`  `(Constructor`  ` reaff`  `.Commit`  `Democrats`  `blockquote`  ` Kavanaugh`  ` overwhelmingly`

**C54**: `惹`  `从`  ` lul`  `前瞻`  `洗`  `派`  `panion`  `こ`  `憎`  `相比`  `混`  `言`  `比较`  `病`  `牵`  ` kom`  `こん`  ` =`  `颈`  `乃`

**C55**: ` `  ` to`  ` for`  `\n`  ` medical`  `'s`  `,`  ` is`  ` in`  ` the`  ` Medical`  ` (`  ` your`  ` a`  `1`  `.`  ` Clinical`  `2`  ` from`  ` clinical`

**C56**: `惹`  `从`  `混`  `派`  `前瞻`  `言`  `相比`  `洗`  `比较`  `牵`  ` lul`  `憎`  `こ`  `科`  `波`  `病`  `乃`  `panion`  `比`  `综`

**C57**: `1`  `2`  `疯狂`  ` Cul`  `!\n\n`  `5`  `.BACK`  `研究`  `BACK`  `.Space`  `4`  `ERVE`  `爆`  `/`  `Critical`  ` Engineering`  `洞`  `石`  `革命`  `8`

**C58**: `.to`  ` dentist`  `To`  `.m`  `.`  ` to`  ` j`  `'s`  `.th`  `.ke`  `C`  `.update`  `.reflect`  `.pol`  `j`  `.te`  `.week`  `.all`  ` `  ` TOM`

**C59**: `症状`  `激素`  ` clinically`  `诱发`  `预防`  `急性`  `疗效`  `阈`  `药物`  `用药`  `监测`  `剂量`  `Decre`  `症`  `有效性`  `降低`  `筛查`  `临床`  `ensitivity`  `可能导致`
