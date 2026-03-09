
Cattle & Buffalo Breed Recognition Project

Steps:

1. Install requirements
pip install -r requirements.txt

2. Create dataset folder structure:

dataset/
   Gir/
   Sahiwal/
   Murrah/
   Jaffarabadi/
   ... (add more breeds)

Each folder must contain images of that breed.

3. Train the model
python train_model.py

4. Test prediction
python predict.py

5. Run web app
streamlit run app.py
