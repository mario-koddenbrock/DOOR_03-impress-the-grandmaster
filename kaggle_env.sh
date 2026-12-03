# Source this to get the Kaggle credentials (only those two) from Mario's kaggle repo.
set -a; eval "$(grep -E '^KAGGLE_(USERNAME|KEY)=' "$HOME/Repository/kaggle/.env")"; set +a
