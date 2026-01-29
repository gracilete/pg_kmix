# PG_KMix

Repositório com código, dados simulados e reais, e resultados para análise de mistura de Gaussian Processes (GPs).

## Estrutura do repositório

- `src/` - código principal  
- `scripts/` - scripts de execução, como `run_train_50eps.sh`, `run_train_earlystop.sh`  
- `data_real/` - dados reais utilizados (`yearpredictionmsd`)  
- `dados_simulados/` - dados sintéticos para experimentos  
- `results/` - resultados de experimentos e tabelas  
- `resultados/` - resultados intermediários dos experimentos  
- `resultados_treino/`, `resultados_treino_w0/` - resultados de treino por configuração  
- `utils.py` - funções utilitárias  


## Dependências

- Python 3.8+  
- PyTorch  
- NumPy  
- Pandas  
- Matplotlib  
- JSON, zipfile (para manipulação de resultados)  

> Certifique-se de instalar as dependências antes de executar os scripts.

## Como rodar

1. Ativar o ambiente:

```bash
conda activate <nome_do_ambiente>

2. Rodar script
bash scripts/run_train_50eps.sh   # Rodar scripts de treino Protocolo 1
bash scripts/run_train_earlystop.sh # Rodar scripts de treino Protocolo 2
bash scripts/run_train_50eps_real.sh # Rodar scripts de treino base Superconductivity e amostra YearPredictionMSD
bash scripts/run_train_50eps_real_full.sh # Rodar scripts de treino YearPredictionMSD

 

