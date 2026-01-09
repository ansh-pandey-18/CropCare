"""
Example Usage Script
Demonstrates how to use the crop disease detection system
"""

import os
from predict import DiseasePredictor, parse_class_name
from disease_solutions import DiseaseSolutionProvider

def example_prediction():
    """Example of making a prediction"""
    print("="*70)
    print("EXAMPLE: Disease Prediction")
    print("="*70)
    
    # Check if model exists
    checkpoint_path = "checkpoints/best_model.pth"
    mappings_path = "checkpoints/class_mappings.json"
    
    if not os.path.exists(checkpoint_path):
        print("\n⚠️ Model not found. Please train the model first:")
        print("   python train.py --data_dir data/plantvillage")
        return
    
    # Initialize predictor
    print("\n1. Loading model...")
    predictor = DiseasePredictor(checkpoint_path, mappings_path)
    
    # Example image path (replace with your image)
    image_path = "example_image.jpg"
    
    if not os.path.exists(image_path):
        print(f"\n⚠️ Example image not found: {image_path}")
        print("   Please provide a plant image to test the model")
        return
    
    # Make prediction
    print(f"\n2. Analyzing image: {image_path}")
    predictions = predictor.predict(image_path, top_k=3)
    
    # Display results
    print("\n3. Prediction Results:")
    print("-" * 70)
    for i, (class_name, confidence) in enumerate(predictions, 1):
        crop, disease = parse_class_name(class_name)
        print(f"\n   {i}. Disease: {disease}")
        print(f"      Crop: {crop}")
        print(f"      Confidence: {confidence:.2f}%")

def example_solutions():
    """Example of getting disease solutions"""
    print("\n" + "="*70)
    print("EXAMPLE: Disease Solutions")
    print("="*70)
    
    # Initialize solution provider
    print("\n1. Loading solutions database...")
    provider = DiseaseSolutionProvider()
    
    # Example diseases
    example_diseases = [
        "Tomato___Late_blight",
        "Potato___Early_blight",
        "Apple___Apple_scab"
    ]
    
    print("\n2. Example Solutions:")
    print("-" * 70)
    
    for disease in example_diseases:
        print(f"\n📋 Disease: {disease}")
        solution = provider.get_solution(disease)
        if solution:
            print(f"   Crop: {solution['crop']}")
            print(f"   Disease Name: {solution['disease_name']}")
            print(f"   Severity: {solution['severity']}")
            print(f"   Prevention Measures: {len(solution['prevention'])} suggestions")
            print(f"   Treatment Options: {len(solution['treatment'])} suggestions")

def example_complete_workflow():
    """Example of complete workflow"""
    print("\n" + "="*70)
    print("EXAMPLE: Complete Workflow")
    print("="*70)
    
    print("\nThis demonstrates the complete workflow:")
    print("1. Load trained model")
    print("2. Predict disease from image")
    print("3. Get treatment recommendations")
    
    print("\nTo run the complete workflow, use:")
    print("   python inference_app.py --image your_image.jpg")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CROP DISEASE DETECTION SYSTEM - EXAMPLES")
    print("="*70)
    
    # Run examples
    example_prediction()
    example_solutions()
    example_complete_workflow()
    
    print("\n" + "="*70)
    print("For more information, see README.md")
    print("="*70)

