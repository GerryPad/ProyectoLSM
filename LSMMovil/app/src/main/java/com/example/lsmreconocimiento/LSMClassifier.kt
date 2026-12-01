package com.example.lsmreconocimiento

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.DataType
import java.io.Closeable

class LSMClassifier(context: Context) : Closeable {

    private val clasesEstaticas = listOf( //Declaracion de la clase y letras estaticas
        "A", "B", "C", "D", "E", "F", "G",
        "H", "I", "L", "M", "N", "O",
        "P", "R", "S", "T", "U", "V",
        "W", "Y"
    )
    private val interpreter: Interpreter
    init {
        // Cargar el modelo desde assets
        val modelo = context.assets.open(
            "lsm_modelo_estatico.tflite"
        ).use { it.readBytes() }

        interpreter = Interpreter( //inicia el interprete de TensorFLow Lite
            java.nio.ByteBuffer.allocateDirect(modelo.size)
                .order(java.nio.ByteOrder.nativeOrder())
                .apply {
                    put(modelo)
                    rewind()
                }
        )

        // Verificar las dimensiones y tipos del modelo
        val entrada = interpreter.getInputTensor(0)
        val salida = interpreter.getOutputTensor(0)
        //validacion de la entradas y salidas del modelo
        require(entrada.shape().contentEquals(intArrayOf(1, 63))) {
            "Entrada inesperada: ${entrada.shape().contentToString()}"
        }

        require(entrada.dataType() == DataType.FLOAT32) {
            "El modelo no utiliza entradas FLOAT32"
        }

        require(salida.shape().contentEquals(intArrayOf(1, 21))) {
            "Salida inesperada: ${salida.shape().contentToString()}"
        }

        require(salida.dataType() == DataType.FLOAT32) {
            "El modelo no utiliza salidas FLOAT32"
        }
    }

    data class Prediccion(
        val letra: String,//letra reconocida por el modelo
        val puntuacion: Float //valor asignado de la letra reconocida
    )

    fun predecir(caracteristicas: FloatArray): Prediccion { //validar las caracteristicas recibidas

        require(caracteristicas.size == 63) {
            "Se esperaban 63 características"
        }
        //prepara entrada y salida
        val entrada = arrayOf(caracteristicas)
        val salida = Array(1) { FloatArray(21) }
        //ejecuta el modelo
        interpreter.run(entrada, salida)
        //puntuaciones de las 21 clases
        val puntuaciones = salida[0]
        //selecciona la letra con mayor puntuacion
        val indice = puntuaciones.indices.maxByOrNull {
            puntuaciones[it]
        } ?: error("No se obtuvo ninguna predicción")
        //devuelve la letra correspondiente a la clase
        return Prediccion(
            letra = clasesEstaticas[indice],
            puntuacion = puntuaciones[indice]
        )
    }

    override fun close() {
        interpreter.close()
    }
}
