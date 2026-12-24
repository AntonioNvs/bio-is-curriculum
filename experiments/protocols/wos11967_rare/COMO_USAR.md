# Preparação e avaliação do WOS11967

Use o ambiente do projeto com Python 3, NumPy, pandas, SciPy e scikit-learn. Execute os comandos desta seção dentro de `protocolo/`. Os scripts preparam os dados e calculam métricas. O treinamento continua no código do projeto. As saídas devem ser diretórios novos.

## Dados e máscaras

A pasta `wos11967/` deste pacote contém apenas índices e contagens. Aponte `/dados/wos11967` para a pasta dos dados originais da extensão de 22/12, com `texts.txt`, `score.txt` e `splits/split_5.pkl`. O gerador verifica os três hashes antes de utilizar os arquivos. Para reproduzir as máscaras, execute

```bash
python wos_raro.py /dados/wos11967 --saida conferido
```

Na geração, a separação treino/validação usa a segunda partição estratificada com seed 2018. O sorteio das classes usa 20261224 e o dos textos usa 20261225. O CSV lista os índices originais a partir de zero. O NPZ inclui treino antes e depois da redução, validação e teste por fold. Usar o NPZ fornecido em todas as execuções. Preservar os textos de validação e teste. Os textos removidos do treino não participam da sonda, nem do vocabulário ou do cálculo do IDF.

## Integração no projeto

Disponibilize `wos_raro.py` no caminho de importação. Somente para a condição com escassez induzida, no bloco que carrega o fold e chama `split_train_val`, use o trecho abaixo, dentro da cronometragem. Mantenha em seguida as atribuições originais de `X_train`, `y_train`, validação e textos a partir de `split`.

```python
from wos_raro import load_rare_fold

split, X_test, y_test, texts_test = load_rare_fold(
    "/dados/wos11967", "/caminho/protocolo/wos11967", cfg.fold
)
y_test_texts = y_test
```

Fixe `train_fraction=1.0` e `random_state=42`. Varie apenas `train_seed` entre as sementes do protocolo. Em Raw, use `raw_upsample_min_count=None` ou `5`, respectivamente. Em SPURS, use `biois_group_duplicates=True` e o tratamento padrão do artigo após a seleção. Deixe desligada a restauração exploratória de classes. Salve as contagens antes e depois da seleção, os textos únicos, os passos, as predições e os tempos registrados e ajustados. Use o último checkpoint planejado e preserve a configuração de cada execução.

## Avaliação

Para um encoder e uma seed, organizar os cinco diretórios de `fold0` a `fold4` na pasta de resultados. Em cada um, copiar o `predictions_test.csv` de cada condição com o nome `min2.csv`, `min5.csv` ou `spurs.csv`. A coluna `idx` deve ser o índice local de teste a partir de zero. O avaliador confere os índices e o gabarito contra os dados originais. Exemplo de uso

```bash
python avaliar_wos.py /dados/wos11967 /resultados/roberta/42 --saida resumo_roberta_42
```

Em `resumo.csv`, ler primeiro a linha `rare` e a coluna `min5_minus_min2_pp`. Depois verificar `spurs_minus_min5_pp`, as linhas `other`, `k2`, `k3`, `k4` e `pooled_all`. As três primeiras colunas de valores são F1 em porcentagem e as diferenças estão em pontos percentuais. O arquivo `por_classe_fold.csv` traz as 165 células. O avaliador foi testado com predições artificiais e com gabarito divergente para verificar a detecção de erros.

## Recálculo dos intervalos já usados no artigo

Na pasta vizinha `intervalos/`, o comando abaixo usa os dois ZIPs originais da extensão, `SPURS_atcbench_full_20261221.zip` e `SPURS_extension_final_20261222.zip`, que devem estar juntos em `/dados/extensao`. Trabalhe numa cópia da pasta de scripts, pois os CSVs serão regenerados ali.

```bash
python recalcular_intervalos.py /dados/extensao
```

O programa usa as mesmas 1.000 reamostragens pareadas por fold e classe para os intervalos de 90% e 95%. Em `results_harmonized.csv`, `ci95_low` e `ci95_high` se referem ao bootstrap. As colunas `fold_t95` descrevem a média das diferenças entre folds. TREC coarse é apenas uma análise de sensibilidade. Os tempos por fold se referem às bases originais.
