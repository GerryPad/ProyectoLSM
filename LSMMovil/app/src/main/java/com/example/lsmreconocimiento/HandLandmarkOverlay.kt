/*Define el componente composable encargado de dibujar en la pantalla los 21 landmarks*/
package com.example.lsmreconocimiento

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark

@Composable
//La funcion recibe
fun HandLandmarksOverlay(
    landmarks: List<NormalizedLandmark>, //Coordenadas normalizadas entre 0 y 1 
    //Dimensiones de la imagen procesada
    imageWidth: Int,
    imageHeight: Int,
    //Modifier opcional
    modifier: Modifier = Modifier
) {

    //Lista de pares para las conexiones, siguiendo la anatomia de la mano
    val conexiones = listOf(

        //Pulgar
        0 to 1,
        1 to 2,
        2 to 3,
        3 to 4,

        //Indice
        0 to 5,
        5 to 6,
        6 to 7,
        7 to 8,

        //Medio
        5 to 9,
        9 to 10,
        10 to 11,
        11 to 12,

        //Anular
        9 to 13,
        13 to 14,
        14 to 15,
        15 to 16,

        //Meñique
        13 to 17,
        17 to 18,
        18 to 19,
        19 to 20,

        //Palma
        0 to 17
    )

    Canvas(
        modifier = modifier.fillMaxSize() //Ocupa todo el espacio disponible
    ) {

	//Comprueba que haya 21 landmarks y que las dimensiones sean mayores a 0
        if (
            landmarks.size != 21 ||
            imageWidth <= 0 ||
            imageHeight <= 0
        ) {
            return@Canvas //Salida prematura para evitar errores
        }

        //Llena la pantalla manteniendo la proporcion de la imagen y recortando lo que sobra de ancho y alto
        val escala = maxOf(
            size.width / imageWidth,
            size.height / imageHeight
        )

	//Escalamos el ancho y alto
        val anchoEscalado = imageWidth * escala
        val altoEscalado = imageHeight * escala

	//Calculamos los margenes de recorte
        val desplazamientoX =
            (size.width - anchoEscalado) / 2f

        val desplazamientoY =
            (size.height - altoEscalado) / 2f
            
	//Convertimos las coordenadas normalizadas en pixeles exactos dentro del Canvas
        fun posicion(indice: Int): Offset {

            val punto = landmarks[indice]

            return Offset(
                x = punto.x() * anchoEscalado + desplazamientoX,
                y = punto.y() * altoEscalado + desplazamientoY
            )
        }

	//Dibujar conexiones entre landmarks
        conexiones.forEach { (inicio, fin) ->

            drawLine(
                color = Color(0xFF0F248F),
                start = posicion(inicio),
                end = posicion(fin),
                strokeWidth = 5f
            )
        }

	//Dibujamos los puntos correspondientes a cada landmark
        landmarks.indices.forEach { indice ->

            val punto = posicion(indice)
            drawCircle(
                color = Color.Black,
                radius = 9f,
                center = punto
            )
            
            drawCircle(
                color = Color(0xFF17D918),
                radius = 6f,
                center = punto
            )
        }
    }
}
