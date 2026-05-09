"""
Script para dividir el dataset en conjuntos de entrenamiento, validación y prueba.
- 80% para entrenamiento
- 10% para validación
- 10% para pruebas
"""

import pandas as pd
import os
from sklearn.model_selection import train_test_split


def split_dataset(input_file='data/data_cleaned.csv', 
                  train_output='data/train.csv',
                  val_output='data/validation.csv',
                  test_output='data/test.csv',
                  random_state=42):
    """
    Divide el dataset en conjuntos de entrenamiento (80%), validación (10%) y prueba (10%).
    
    Parameters:
    -----------
    input_file : str
        Ruta del archivo CSV a dividir
    train_output : str
        Ruta donde guardar el conjunto de entrenamiento
    val_output : str
        Ruta donde guardar el conjunto de validación
    test_output : str
        Ruta donde guardar el conjunto de prueba
    random_state : int
        Semilla para reproducibilidad
    """
    
    # Validar que el archivo existe
    if not os.path.exists(input_file):
        print(f"❌ Error: El archivo '{input_file}' no existe")
        print(f"   Por favor, ejecuta primero 'python data/prepare_data.py'")
        return False
    
    try:
        # Cargar el dataset limpio
        print(f"📖 Leyendo archivo: {input_file}")
        df = pd.read_csv(input_file)
        print(f"✅ Dataset cargado: {len(df)} filas, {df.shape[1]} columnas")
        
        # Mostrar distribución de Target
        print(f"\n📊 Distribución de Target en dataset original:")
        print(df.iloc[:, 0].value_counts())
        
        # Primera división: 80% entrenamiento + validación, 10% prueba
        df_train_val, df_test = train_test_split(
            df, 
            test_size=0.10, 
            random_state=random_state,
            stratify=df.iloc[:, 0]  # Mantener proporción de clases
        )
        
        # Segunda división: De los 80%, separar en 80% entrenamiento (=64%), 20% validación (=16%)
        # Para que al final tengamos 80-10-10, dividimos los 90% en 8/9 entrenamiento y 1/9 validación
        df_train, df_val = train_test_split(
            df_train_val,
            test_size=0.1111,  # 10% de 90% ≈ 10%
            random_state=random_state,
            stratify=df_train_val.iloc[:, 0]  # Mantener proporción de clases
        )
        
        # Guardar los conjuntos
        print(f"\n💾 Guardando conjuntos...")
        
        df_train.to_csv(train_output, index=False)
        print(f"✅ Entrenamiento guardado: {train_output} ({len(df_train)} filas)")
        
        df_val.to_csv(val_output, index=False)
        print(f"✅ Validación guardado: {val_output} ({len(df_val)} filas)")
        
        df_test.to_csv(test_output, index=False)
        print(f"✅ Prueba guardado: {test_output} ({len(df_test)} filas)")
        
        # Mostrar estadísticas detalladas
        print(f"\n📊 Estadísticas de división:")
        print(f"   Total original:  {len(df)} filas (100%)")
        print(f"   Entrenamiento:   {len(df_train)} filas ({len(df_train)/len(df)*100:.2f}%)")
        print(f"   Validación:      {len(df_val)} filas ({len(df_val)/len(df)*100:.2f}%)")
        print(f"   Prueba:          {len(df_test)} filas ({len(df_test)/len(df)*100:.2f}%)")
        
        # Mostrar distribución de Target en cada conjunto
        print(f"\n📈 Distribución de Target por conjunto:")
        
        print(f"\n🏋️  Entrenamiento:")
        print(df_train.iloc[:, 0].value_counts())
        
        print(f"\n✔️  Validación:")
        print(df_val.iloc[:, 0].value_counts())
        
        print(f"\n🧪 Prueba:")
        print(df_test.iloc[:, 0].value_counts())
        
        print(f"\n✅ División completada exitosamente!")
        return True
        
    except Exception as e:
        print(f"❌ Error al dividir el dataset: {str(e)}")
        return False


if __name__ == "__main__":
    split_dataset()
