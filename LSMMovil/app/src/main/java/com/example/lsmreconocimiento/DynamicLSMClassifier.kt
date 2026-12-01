/*Encapsula la carga y ejecución del modelo TensorFlow Lite para clasificar las señas dinamicas de LSM; 
implementa Closeable para liberar recursos nativos del interprete*/

package com.example.lsmreconocimiento

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.DataType
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

class DynamicLSMClassifier(
    context: Context
) : Closeable {

    //Lista fija cuyo orden debe coincidir con la salida del modelo 
    private val clasesDinamicas = listOf(
        "J", "K", "Q", "X", "Z", "Ñ"
    )

    /*Motor de ejecucion de TensorFlow Lite, toma los datos (las 4950 caracteristicas de una seña) 
    y las pasa por el modelo para determinar la probabilidad de cada letra, sin necesidad de enviarlo 
    a un servidor externo.*/
    private val interpreter: Interpreter

    init {

        //Abre el modelo dinamico entrenado y procede a leer sus bytes en memoria
        val modelo = context.assets.open(
            "lsm_modelo_dinamico.tflite"
        ).use {
            it.readBytes()
        }

	//Reseva un buffer de memoria
        val buffer = ByteBuffer.allocateDirect(
            modelo.size
        ).order(ByteOrder.nativeOrder())

        buffer.put(modelo) //Copia los bytes del modelo 
        buffer.rewind() //Deja el puntero al inicio antes de crear al interpreter

        interpreter = Interpreter(buffer)

        //Comprobación de dimensiones
        val entrada = interpreter.getInputTensor(0)
        val salida = interpreter.getOutputTensor(0)
	
	//Se verifica que la entrada tenga 1 muestra a la vez con 4950 valores numericos
        require(
            entrada.shape().contentEquals(
                intArrayOf(1, 4950)
            )
        ) {
            "Dimensiones de entrada incorrectas: " +
                    entrada.shape().contentToString()
        }

	//Se verifica que la salida tenga 1 muestra a la vez con 6 puntuaciones
        require(
            salida.shape().contentEquals(
                intArrayOf(1, 6)
            )
        ) {
            "Dimensiones de salida incorrectas: " +
                    salida.shape().contentToString()
        }
        
	//Tanto salida como entrada deben utilizar el mismo tipo de dato
        require(entrada.dataType() == DataType.FLOAT32) {
            "El modelo requiere entrada FLOAT32"
        }

        require(salida.dataType() == DataType.FLOAT32) {
            "El modelo requiere salida FLOAT32"
        }
    }

    //Estructura de datos que agrupa el resultado de una inferencia con letra (string) y puntuacion (float)
    data class PrediccionDinamica(
        val letra: String,
        val puntuacion: Float
    )

    fun predecir(
        caracteristicas: FloatArray
    ): PrediccionDinamica {
	
	//Comprobamos que el arreglo recibido tenga exactamente 4950 elementos
        require(caracteristicas.size == 4950) {
            "Se esperaban 4950 características"
        }

	//Envuelve las caracteristicas  y la salida (para ver si se forman de 1x4950 y de 1x6)
        val entrada = arrayOf(caracteristicas)

        val salida = Array(1) {
            FloatArray(6)
        }
	
	//Llamamos a interpreter para obtener las probabilidades de cada clase
        interpreter.run(entrada, salida)

        val puntuaciones = salida[0]

	//Buscamos el indice con mayor puntuacion y devolvemos ese indice
        val indice = puntuaciones.indices.maxByOrNull {
            puntuaciones[it]
        } ?: error("No se obtuvo ninguna predicción")

        return PrediccionDinamica(
            letra = clasesDinamicas[indice],
            puntuacion = puntuaciones[indice]
        )
    }

    //Liberamos la memoria nativa asociada al interprete cuando ya no se necesite (como al salir de la pantalla)
    override fun close() {
        interpreter.close()
    }
}
