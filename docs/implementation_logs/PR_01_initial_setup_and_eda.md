# Pull Request: Initial Project Setup & Basic EDA

## 📌 Description
This PR introduces the foundational directory structure, environment configurations, and the initial Exploratory Data Analysis (EDA) for the YelpZip GNN project. It establishes the team's standard workflow and prepares the labeled dataset for the next steps in graph construction and sampling.

## 🛠️ Changes Made

### 1. Repository Structure & Configuration
- **Directory Setup:** Initialized the standard project structure (`data/`, `src/`, `scripts/`, `models/`, `docs/`, `app/`, `test/`, `configs/`) following the competition guidelines. Added `.gitkeep` files to track empty directories.
- **Git Configuration:** Configured `.gitignore` to prevent uploading heavy datasets, model checkpoints, and sensitive environment variables (`.env`). Added `.env.example` as a template.
- **Environment Management:** Created `environment.yml` specifying dependencies for Python (`>=3.9, <3.12`), PyTorch, PyTorch Geometric (PyG), NetworkX, and core Data Science libraries (Pandas, Scikit-learn, etc.).
- **Documentation:** Added `README.md`, `docs/directory_guide.md`, `docs/workflow_guide.md`, and `docs/progress_and_todo.md` to establish team workflow and repo conventions.

### 2. Data Preprocessing & EDA (`work.ipynb`)
- **Data Validation:** Loaded the raw YelpZip dataset (~608k reviews) and verified there are no missing values or full duplicates.
- **Label Conversion:** Mapped original labels to the competition standard: Fake reviews (`-1` → `1`), Normal reviews (`1` → `0`). 
  - *Class Imbalance Ratio:* Normal (86.78%) vs Fake (13.22%) (approx. 6.6:1).
- **EDA Visualizations:** 
  - Plotted the overall label distribution (Bar chart & Pie chart).
  - Compared rating distributions between normal and fake reviews.
- **Data Export:** Saved the preprocessed dataset as `data/yelpzip_labeled.csv` for downstream pipeline usage.

## 🚀 Next Steps (To-Do)
- Team discussion to decide on the **Custom Relation(s)** (e.g., text similarity, user burst patterns, rating deviation).
- Perform density-centric subgraph sampling.
- Split the dataset into Train / Valid / Test sets.
- Develop node feature extraction pipelines.

## 💡 Notes for Reviewers
- Please review the proposed `environment.yml` and let me know if any additional libraries are needed.
- The `work.ipynb` is currently serving as our experimentation notebook. Following our workflow, future feature engineering and relation building logic will be modularized into the `src/` directory.
