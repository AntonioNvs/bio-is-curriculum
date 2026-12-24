# SPURS · revisão de 24 de dezembro

O PDF foi compilado diretamente do ZIP do Overleaf. Para editar, importe apenas o ZIP interno e abra `main.tex`. O protocolo abaixo é uma proposta. As partições e os scripts foram conferidos em CPU. Nenhum modelo novo foi treinado.

Antes de submeter, conferir as médias históricas de Bengio, SPDCL e PMD na Tabela 9 com os registros da V8. A comparação é apenas descritiva. Atualizar também a cópia anônima e, sem login, conferir se ela contém os dois CSVs em `analysis/paper/out/` e se `python3 analysis/paper/verify_paper_tables.py` reproduz os pontos das Tabelas 4 a 6.

## 1. Prioridade · classes raras no WOS11967

O quanto o treino completo ganha ao repetir exemplos raros até chegar a cinco por classe? Quanto da diferença para o SPURS sobra depois disso? No Reuters-90, 130 das 175 linhas de teste do grupo de menor suporte têm texto idêntico no treino com outro rótulo. No WOS11967, os 11.967 textos são distintos após retirar espaços nas pontas. É uma oportunidade de testar a explicação sob escassez induzida, com o teste intacto.

**Desenho proposto.** Manter os cinco folds e a validação original. Em cada fold, reduzir 11 das 33 classes no treino. Quatro ficam com dois textos, três com três e quatro com quatro. Cada classe passa pela condição rara uma ou duas vezes. Manter as mesmas máscaras entre modelos, métodos e seeds. Os 55 pares classe–fold reúnem 3.981 linhas de teste de classes tornadas raras.

| Condição | Treino após a redução |
|---|---|
| Raw-min2 | Usar todos os textos restantes, três épocas, sem cópias adicionais. |
| Raw-min5 | Repetir até cinco por classe, somando 22 cópias, com as mesmas três épocas e o mesmo cronograma. |
| SPURS | Usar as mesmas 22 cópias antes da sonda, agrupar duplicatas na validação interna e seguir o protocolo de três fases de duas épocas do artigo. |

O sorteio 143 foi o primeiro a preservar o número de lotes entre os dois Raw nos cinco folds, sem consultar desempenho. Com lotes de 32, sem descartar o último e com uma atualização por lote, os dois Raw fazem 543, 528, 561, 540 e 552 atualizações. Conferir nos logs. Medir tempos dos três métodos e relatar eventuais diferenças. A igualdade de passos vale apenas entre os dois Raw.

**Execução.** ModernBERT-base e RoBERTa-base, seeds de treino 42, 1042 e 2042. São 90 ajustes. Começar pelo fold 0 com seed 42 para conferir os tempos e as cópias antes de ampliar. A estimativa de 10 a 12 horas de GPU usa a Tabela 6 como referência e interpola o custo de três épocas entre duas e seis. O tempo pode mudar com o encoder, a GPU e a redução do treino.

**Análise.** Para cada encoder e seed, calcular a média de F1 de Raw-min5 menos Raw-min2 nos 55 pares raros. Calcular cada F1 no teste inteiro do fold, preservando falsos positivos de outras classes. Em seguida, comparar SPURS com Raw-min5, mostrar as demais classes, o macro-F1 global e a variação entre seeds. Registrar eventual perda de classe na seleção. Não tratar os folds ou as 55 células como réplicas independentes. Se o padrão mudar, delimitar o resultado do Reuters. O WOS simula escassez e não substitui uma nova partição do próprio Reuters por documento.

## 2. Se houver tempo · treino completo com o orçamento do SPURS

Nas três bases externas originais, duas passagens terminam antes do SPURS e seis alcançam o maior macro-F1. Treinar com o tempo que sobra permite verificar se a seleção ainda acrescenta algo. Usar ModernBERT-base e seed 42 nos cinco folds, sem reduzir classes.

A coluna `target_s` de `intervalos/tempos_por_fold.csv` desconta somente as duas avaliações intermediárias do SPURS. As médias por fold são 541,0 s em OHSUMED, 96,0 s no Twitter e 360,8 s no WOS11967. A interpolação linear sugere 2,31, 2,67 e 2,36 passagens, respectivamente. Calibrar os passos com a vazão local sem consultar os resultados de teste. Planejar o decaimento da taxa de aprendizagem para esse orçamento e registrar o desvio real. Se mudar a máquina, medir o SPURS lado a lado. Com tempos anteriores comparáveis, os 15 novos treinos somariam cerca de 1,4 hora de GPU, fora a calibração.

## 3. Opcional · estabilidade

Repetir SPURS e Raw@2 nas três bases externas originais com seeds 1042 e 2042. Os 60 ajustes adicionais custariam cerca de 5,4 horas pelos tempos registrados. Relatar se a direção das diferenças muda entre as três seeds.

As instruções para preparar e avaliar os novos folds estão em `protocolo/COMO_USAR.md`.
