# Tech Challenge — Fase 1 (IADT)
## Sistema de apoio ao diagnóstico de câncer de mama

Classificação de tumores mamários em **maligno** ou **benigno** a partir de
características extraídas de imagens digitalizadas de punção aspirativa por agulha
fina (PAAF), usando algoritmos de Machine Learning.

---

## O dataset

`breast-cancer.csv` — Breast Cancer Wisconsin (Diagnostic), UCI / Kaggle
<https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data>

| | |
|---|---|
| Pacientes | 569 |
| Features preditoras | 30 (numéricas contínuas) |
| Alvo | `diagnosis` — `M` (maligno) / `B` (benigno) |
| Distribuição | 357 benignos (62,7%) · 212 malignos (37,3%) |
| Valores ausentes | nenhum |

As 30 features são 10 medidas do núcleo celular (raio, textura, perímetro, área,
suavidade, compacidade, concavidade, pontos côncavos, simetria e dimensão fractal),
cada uma reportada em três estatísticas: `_mean` (média), `_se` (erro padrão) e
`_worst` (média dos três piores valores).

---

## Como executar

Pré-requisito: **Python 3.12** (o `shap` ainda não tem wheel para 3.14).

### Criando o ambiente virtual

Com [uv](https://docs.astral.sh/uv/) — recomendado, baixa o Python 3.12 sozinho:

```powershell
uv venv --python 3.12 --seed .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Rodando o projeto

Execute todas as células em ordem (**Run → Run All Cells**). O fluxo completo leva
cerca de 1 minuto.

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

---

## O que é gerado

Todos os artefatos vão para a pasta `outputs/`:

| Arquivo | Conteúdo |
|---|---|
| `01_distribuicoes.png` | Distribuição das 6 features mais discriminantes, por diagnóstico |
| `02_boxplots.png` | Dispersão e sobreposição entre as classes |
| `03_correlacao.png` | Matriz de correlação das 30 features |
| `04_matriz_confusao.png` | Matrizes de confusão dos 3 modelos |
| `05_curvas_roc.png` | Curvas ROC comparadas |
| `06_feature_importance.png` | Feature importance nativa e por permutação |
| `07_shap_summary.png` | SHAP — impacto global de cada feature |
| `08_shap_caso.png` | SHAP — explicação individual de uma paciente |

---

# Relatório técnico

## 1. O problema

Uma rede de hospitais especializada no atendimento à mulher precisa acelerar a triagem de
exames. O volume de laudos cresce e a fila do patologista é primeiro a chegar, primeiro a
sair — sem nenhuma priorização por risco.

O ponto que orienta todas as decisões deste projeto é que **os dois erros possíveis não
custam a mesma coisa**:

| Erro | Consequência | Custo |
|---|---|---|
| Falso positivo | Exame adicional e ansiedade | Recuperável |
| Falso negativo | Paciente com câncer liberada como saudável | Potencialmente fatal |

Essa assimetria reaparece em cada escolha técnica adiante: na métrica de seleção, no ajuste
do limiar e no papel reservado ao médico.

---

## 2. Discussões da análise exploratória

**A base chega íntegra.** A auditoria não encontrou valores ausentes, linhas duplicadas, IDs
repetidos nem valores negativos em medidas que só podem ser positivas. A etapa de limpeza,
portanto, é de **verificação documentada** — não de correção. Registrar isso importa: a
ausência de tratamento não é ausência de checagem.

**A distribuição é desbalanceada, mas moderadamente:** 357 benignos (62,7%) contra 212
malignos (37,3%). Não é o caso de 99/1 que justificaria reamostragem sintética. Tratamos o
desbalanceamento onde ele de fato importa — na escolha da métrica e no ajuste do limiar —,
não criando dados artificiais.

**O que separa as classes tem leitura clínica direta.** Ordenando as features pela diferença
percentual entre malignos e benignos, o topo descreve duas coisas:

- **Tamanho do núcleo** — `area_worst`, `perimeter_worst`, `radius_worst`
- **Irregularidade do contorno** — `concave points_worst`, `concavity_mean`

Isso coincide com a literatura: células malignas são maiores e têm bordas mais recortadas.
No extremo oposto, suavidade, simetria e dimensão fractal quase não discriminam — servem no
máximo como desempate.

**As distribuições se sobrepõem no meio.** Os histogramas mostram duas curvas bem separadas
nas caudas e uma zona de sobreposição central. É exatamente nessa faixa que estão os casos
difíceis — e é para ela que o sistema foi desenhado a devolver a decisão ao especialista.

**Há multicolinearidade forte.** Raio, perímetro e área apresentam correlação acima de 0,95
entre si, porque medem essencialmente a mesma grandeza por caminhos diferentes. Isso não
invalida os modelos, mas muda como a explicabilidade deve ser lida — ver a seção 6.

---

## 3. Estratégias de pré-processamento

| Transformação | Decisão | Por quê |
|---|---|---|
| Coluna `id` | Removida | Número de prontuário, sem significado clínico; mantê-la ensinaria ruído ao modelo |
| Alvo `diagnosis` | `M` → 1, `B` → 0 | **Maligno é a classe positiva** por ser o evento de risco: todo recall e precisão reportados se referem a detectar câncer |
| 30 features numéricas | `StandardScaler` | As escalas divergem em ordens de grandeza (`area_mean` chega a 2500; `smoothness_mean` fica em 0,1). Sem padronizar, o KNN enxergaria praticamente só a área |
| Variáveis categóricas | Nenhuma a codificar | As 30 preditoras já são numéricas contínuas — não há *one-hot encoding* a fazer |

**A padronização vive dentro de um `Pipeline`.** Essa é a decisão metodológica mais
importante do pré-processamento: média e desvio-padrão são estimados apenas com os dados de
treino de cada *fold*, nunca com os de validação ou teste. Padronizar a base inteira antes
de dividir vazaria informação e deixaria as métricas otimistas.

**A separação é 80/20, estratificada e com semente fixa.** A estratificação garante a mesma
proporção de malignos em treino e teste — sem ela, o conjunto de teste poderia sair com
poucos casos positivos e o recall medido seria sorte amostral. O conjunto de teste
permanece **intocado** até a avaliação final.

---

## 4. Modelos usados e por quê

Três algoritmos de **famílias diferentes**, deliberadamente, para não apostar tudo numa
única hipótese sobre a estrutura dos dados.

| Modelo | Família | Por que está aqui |
|---|---|---|
| **Regressão Logística** | Linear | Padrão-ouro em medicina: entrega probabilidade e coeficientes legíveis como razão de chances |
| **Random Forest** (300 árvores) | *Ensemble* de árvores | Captura não linearidades e interações; robusta à multicolinearidade observada; feature importance nativa |
| **KNN** (k=5) | Distância | Lógica intuitiva no contexto clínico: *"este caso se parece com quais pacientes já conhecidos?"* |

**Por que não uma rede neural?** Com 569 amostras e 30 features tabulares, uma rede teria
mais parâmetros que dados e não superaria métodos de árvore. Além disso, explicabilidade era
requisito — e em dados tabulares desse porte, árvores com SHAP entregam mais interpretação
com menos risco.

A comparação entre os três é feita por **validação cruzada 5-fold estratificada dentro do
treino**. O modelo é escolhido sem que o conjunto de teste seja consultado; caso contrário,
o número final estaria contaminado pela própria seleção.

---

## 5. Resultados e interpretação

### A métrica de seleção

**Não é accuracy.** Numa base 63% benigna, um classificador que respondesse "benigno" para
todos teria 63% de accuracy e recall zero — inútil e perigoso, com a accuracy mascarando o
fato.

A métrica principal é o **recall da classe maligna** (dos tumores realmente malignos,
quantos foram encontrados), porque maximizá-lo é minimizar o falso negativo. O **F1-score
entra como desempate**, já que recall sozinho é burlável: marcar todos como malignos daria
recall de 100%. O F1 impede a escolha de um alarmista.

### Desempenho no conjunto de teste (114 pacientes)

| Modelo | Accuracy | Precisão | Recall | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 0,9649 | 0,9750 | **0,9286** | 0,9512 | 0,9960 | 3 | 1 |
| **Random Forest** ✅ | **0,9737** | **1,0000** | **0,9286** | **0,9630** | 0,9944 | 3 | **0** |
| KNN (k=5) | 0,9561 | 0,9744 | 0,9048 | 0,9383 | 0,9823 | 4 | 1 |

Regressão Logística e Random Forest **empataram no recall** (0,9286). O desempate pelo F1
elegeu a **Random Forest** (0,9630 contra 0,9512).

### Matriz de confusão do modelo campeão

| | Previsto benigno | Previsto maligno |
|---|---|---|
| **Real benigno** | 72 | 0 |
| **Real maligno** | 3 | 39 |

Precisão de 100% na classe maligna: quando o modelo afirma "maligno", ele acerta. O problema
está nos **3 falsos negativos** — e a análise das probabilidades desses casos mostra que o
modelo estava *hesitando*, não errando com confiança.

### O limiar é uma decisão clínica, não estatística

| Limiar | Recall | Precisão | Falsos negativos | Falsos positivos |
|---|---|---|---|---|
| 0,50 *(convenção)* | 0,9286 | 1,0000 | 3 | 0 |
| 0,40 | 0,9286 | 0,9750 | 3 | 1 |
| 0,30 | 0,9286 | 0,9512 | 3 | 2 |
| 0,20 | 0,9524 | 0,8511 | 2 | 7 |
| **0,10** | **1,0000** | 0,7925 | **0** | 11 |

O modelo **tinha** a informação necessária para capturar os três casos perdidos: eles não
estavam invisíveis, estavam abaixo do corte. Escolher esse ponto é decidir quanto exame
extra o serviço aceita fazer para reduzir o risco de perder um caso — uma decisão do corpo
clínico, não do cientista de dados. Os laudos da seção prática adotam **0,30**, mais
conservador que o padrão.

---

## 6. Explicabilidade

Três técnicas complementares, calculadas de formas independentes:

| Técnica | O que mede | Limitação |
|---|---|---|
| Coeficientes da Regressão Logística | Razão de chances por desvio-padrão | Diluída pela multicolinearidade — não ler isoladamente |
| Feature importance (Random Forest) | Redução de impureza no treino | Enviesada para features de alta cardinalidade |
| **Permutation importance** | Queda de *recall* ao embaralhar cada feature, **no teste** | A mais honesta das três |
| **SHAP** | Contribuição de cada feature, global e por paciente | Custo computacional maior |

O ponto decisivo é a **convergência**. Ordenando pelo *rank* médio das três técnicas:

| Feature | RF | Permutação | SHAP | Rank médio |
|---|---|---|---|---|
| `area_worst` | 2 | 2 | 1 | **1,7** |
| `concave points_worst` | 3 | 1 | 3 | **2,3** |
| `perimeter_worst` | 1 | 5 | 2 | **2,7** |
| `concave points_mean` | 4 | 4 | 4 | **4,0** |

As três técnicas são calculadas por caminhos completamente diferentes e ainda assim
apontam as mesmas features no topo. Essa concordância indica que o modelo aprendeu o
**sinal clínico real** — tamanho do núcleo (`area`, `perimeter`) e irregularidade do
contorno (`concave points`) — e não um atalho espúrio dos dados.

O gráfico *waterfall* do SHAP entrega o que de fato importa no consultório: a explicação de
**uma paciente específica**, feature por feature, partindo da probabilidade média da base
até a previsão final. É o formato que um médico consegue conferir contra o que vê na lâmina.

---

## 7. Análise crítica

**O modelo pode ser usado na prática — como copiloto, nunca como decisor.** Três usos
concretos: priorização da fila do patologista, segunda opinião automática em caso de
divergência, e triagem em unidades sem mastologista.

As limitações são igualmente concretas: base de **fonte única** e dos anos 1990, sem
garantia de transferência para a população brasileira; o modelo **não lê a imagem** (consome
medidas já extraídas, e uma extração diferente degrada as previsões **em silêncio**); e
falta **contexto clínico** — idade, histórico familiar, BRCA.

A discussão completa, incluindo o plano de validação prospectiva e os riscos operacionais,
está na seção **Análise crítica** ao final do `main.ipynb`.

> Este sistema não diagnostica: ele ordena, alerta e explica.
> **A palavra final é sempre do médico.**
