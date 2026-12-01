/*Envuelve la API de MediaPipe Tasks Vision en Android para detectar los 21 puntos clave de la mano 
implemenetando Closeable para liberar recursos del detector cuando deje de usarse.*/

package com.example.lsmreconocimiento

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mediapipe.tasks.vision.core.RunningMode
import java.io.Closeable

//Creamos una instancia
class HandLandmarkerHelper(context: Context) : Closeable {

    private val detector: HandLandmarker

    init {
    	//Cargamos el modelo oficial de deteccion de manos desde la carpeta assets del proyecto
        val opcionesBase = BaseOptions.builder()
            .setModelAssetPath("hand_landmarker.task")
            .build()

        val opciones = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(opcionesBase)
            .setRunningMode(RunningMode.IMAGE) //Configuramos el detector en modo imagen para procesar un Bitmap en cada llamada a detectar en lugar de un flujo de video con marcas de tiempo
            .setNumHands(1)
            .build()

	//Iniciamos el motor de MediaPipe para recibir imagenes
        detector = HandLandmarker.createFromOptions(
            context,
            opciones
        )
    }

    //Recibimos un Bitmap (un cuadro convertido desde la camara)
    fun detectar(bitmap: Bitmap): HandLandmarkerResult {
	
	//Envolvemos el Bitmap en el formato MPImage que espera MediaPipe
        val imagen = BitmapImageBuilder(bitmap).build() 

	//Llamamos al detector y devolvemos un resultado con la deteccion de los landmarks
        return detector.detect(imagen)
    }

    //Liberamos recursos asociados a HandLandmarker al cerrar pantalla o liberar el componente
    override fun close() {
        detector.close()
    }
}
