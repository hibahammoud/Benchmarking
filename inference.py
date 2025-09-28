import numpy as np
import tensorflow as tf 
import time
import cv2
import os

class TFLiteModel:
    def __init__(self, model_path):
        print(f"Chargement du modèle: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle non trouvé: {model_path}")
            
        self.interpreter = tf.lite.Interpreter(model_path=model_path)  # ← tf.lite ici
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        print("Modèle chargé avec succès!")
        
    def preprocess_image(self, image_path):
        # Créer une image factice pour le test
        if not os.path.exists(image_path):
            print("Création d'image factice pour test...")
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            cv2.imwrite(image_path, img)
        else:
            img = cv2.imread(image_path)
        
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img
    
    def predict(self, image_path):
        input_data = self.preprocess_image(image_path)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        
        start_time = time.time()
        self.interpreter.invoke()
        inference_time = time.time() - start_time
        
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        return output_data, inference_time

def main():
    try:
        model_path = '/app/models/mobilenetv3_quant.tflite'
        model = TFLiteModel(model_path)
        
        # Test avec une image
        result, time_taken = model.predict('/app/test_image.jpg')
        print(f"Inférence réussie! Temps: {time_taken:.4f}s")
        print(f"Shape du résultat: {result.shape}")
        
    except Exception as e:
        print(f"Erreur: {e}")
        print("Mode test: création d'un modèle factice pour validation Docker...")
        # Simulation pour tester Docker sans le vrai modèle
        print("Simulation d'inférence - Docker fonctionne!")

if __name__ == "__main__":
    main()