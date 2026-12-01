/*Implementa la pantalla de deletreo de palabras con Jetpack Compose conectandose con la camara (CameraScreen)
para recibir letras predichas y permitir que el usuario las confirme o rechace.*/

package com.example.lsmreconocimiento

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults

@Composable
//Administra el flujo de la sesión
fun DeletreoScreen( onRegresar: () -> Unit ){
    //Para guardar la letra predicha o null (cuando espera nueva predicción)
    var letraPredicha by remember {
        mutableStateOf<String?>(null)
    }
    
    //Para almacenar el puntaje(confianza) asociado a la predicción actual
    var puntuacion by remember {
        mutableFloatStateOf(0f)
    }

    //Lista mutable con las letras que el usuario acepto
    val letrasConfirmadas = remember {
        mutableStateListOf<String>()
    }

    //Booleano para indicar si el usuario ya termino de formar la palabra
    var finalizado by remember {
        mutableStateOf(false)
    }

    var reinicio by remember { mutableIntStateOf(0) } //Entero que aumenta cada vez que se necesita reiniciar el ciclo de captura en CameraScreen
    var esperandoRetiro by remember { mutableStateOf(false) } //Controla el mensaje de instruccion al usuario
    val puedeReconocer = !finalizado && letraPredicha == null

    val palabra = letrasConfirmadas.joinToString("") //Unimos todas las letras en una sola palabra

    //Switch para alternar entre modo normal y fluido
    var modoFluido by remember {
        mutableStateOf(false)
    }
    
    //Contenedor principal
    Box(
        modifier = Modifier
            .fillMaxSize() //Pantalla completa
            .background(Color(0xFF101820)) //Fondo oscuro
    ) {

        //Se coloca CamaraScreen en el fondo
        CameraScreen(
            onRegresar = onRegresar,
            
            //Activamos la logica de deletreo mientras no se haya finalizado la palabra
            modoDeletreo = true,
            habilitado = !finalizado,
            
            //Sincronizamos los reinicios de captura y la modalidad elegida
            reinicio = reinicio,
            modoFluido = modoFluido,

	    //Recibe letra y score desde camara; acepta solo si no se ha finalizado y la letra predicha no es nula,
	    //para evitar sobreescribir predicciones pendientes de validacion
            onPrediccion = { letra, score ->
                if (!finalizado && letraPredicha == null) {
                    letraPredicha = letra
                    puntuacion = score
                    esperandoRetiro = false
                }
            }
        )

        //Boton "Regresar" para volver a la pantalla anterior
        Button(
            onClick = onRegresar,

            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(16.dp)
        ) {

            Text("← Regresar")
        }

	//Mostramos un switch que cambia de color de acuerdo al valor de Normal o Fluido
        Row(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(
                    top = 16.dp,
                    end = 16.dp
                )
                .background(
                    color = Color(0xFF17212B).copy(alpha = 0.88f),
                    shape = RoundedCornerShape(16.dp)
                )
                .padding(
                    horizontal = 12.dp,
                    vertical = 4.dp
                ),

            verticalAlignment = Alignment.CenterVertically,

            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {

            Text(
                text = if (modoFluido) {
                    "Fluido"
                } else {
                    "Normal"
                },

                color = if (modoFluido) {
                    Color(0xFF4CAF50)
                } else {
                    Color.White
                },

                fontSize = 16.sp,
                fontWeight = FontWeight.Bold
            )

            Switch(
                checked = modoFluido,

                onCheckedChange = { nuevoModo ->
                    modoFluido = nuevoModo
                },

                colors = SwitchDefaults.colors(
                    checkedThumbColor = Color.White,
                    checkedTrackColor = Color(0xFF388E3C),
                    uncheckedThumbColor = Color.White,
                    uncheckedTrackColor = Color(0xFF616161)
                )
            )
        }
        
        //Panel superior: permite la visualizacion de letra o palabra completada
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .padding(
                    start = 16.dp,
                    end = 16.dp,
                    top = 90.dp
                )
                .background(
                    color = Color(0xFF17212B),
                    shape = RoundedCornerShape(20.dp)
                )
                .padding(16.dp),

            horizontalAlignment = Alignment.CenterHorizontally
        ) {

            Text(
                text = "Deletreo LSM",
                color = Color.White,
                fontSize = 24.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(
                modifier = Modifier.height(12.dp)
            )

	    //Cambiamos el subtitulo de acuerdo a si finalizado es true o si hemos detectado una letra
            Text(
                text = if (finalizado) {
                    "Palabra completada"
                } else {
                    "Letra detectada"
                },
                color = Color.LightGray,
                fontSize = 18.sp
            )

            Spacer(
                modifier = Modifier.height(12.dp)
            )

            Text(
                text = when {
                    finalizado -> palabra //Texto mostrado cuando se ha finalizado el deletreo
                    letraPredicha != null -> letraPredicha!! //Si hay letra en espera
                    else -> "-" //Cuando no hay prediccion activa
                },

                color = Color(0xFF4CAF50),
                fontSize = if (finalizado) 40.sp else 64.sp,
                fontWeight = FontWeight.Bold,
                textAlign = TextAlign.Center
            )

            if (!finalizado) {

                Spacer(
                    modifier = Modifier.height(8.dp)
                )

                Text(
                    text = if (letraPredicha != null) {
                        "Puntuación: %.3f".format(puntuacion) //Porcentaje de confianza de prediccion
                    } else {
                        "Esperando predicción..."
                    },

                    color = Color.White,
                    fontSize = 16.sp
                )
            }
        }

        //Panel inferior: palabra en progreso y botones de acción
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(16.dp)
                .background(
                    color = Color(0xFF17212B),
                    shape = RoundedCornerShape(20.dp)
                )
                .padding(16.dp),

            horizontalAlignment = Alignment.CenterHorizontally
        ) {

            Text(
                text = "Palabra: $palabra", //Mostramos las letras confirmadas hasta el momento
                color = Color.White,
                fontSize = 22.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(
                modifier = Modifier.height(16.dp)
            )

            if (!finalizado) {

		//Instrucción dinamica
                Text(
                    text = when {

			//Si se ha detectado una letra deletreada en camara
                        letraPredicha != null ->
                            "¿Es correcta la letra?"

			//En caso de que este activado el modo normal
                        esperandoRetiro && !modoFluido ->
                            "Retira la mano y realiza la siguiente seña"

			//En caso de que este activado el modo fluido
                        esperandoRetiro && modoFluido ->
                            "Realiza la siguiente seña"

			//Estado inicial
                        else ->
                            "Realiza una seña frente a la cámara"
                    },

                    color = Color.LightGray,
                    fontSize = 15.sp
                )
                Spacer(modifier = Modifier.height(12.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),

                    horizontalArrangement = Arrangement.spacedBy(16.dp)
                ) {

                    //Botones de control
                    //CONFIRMAR
                    Button(
                        onClick = {

                            letraPredicha?.let { letra ->
				//Agregamos la letra predicha al conjunto de letras confirmadas
                                letrasConfirmadas.add(letra)

				//Limpiamos la variable y la puntuacion para esperar una nueva prediccion
                                letraPredicha = null 
                                puntuacion = 0f
                                
                                esperandoRetiro = true
                                reinicio++
                            }
                        },

                        enabled = letraPredicha != null,

                        modifier = Modifier.weight(1f),

                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF388E3C)
                        )
                    ) {

                        Text(
                            text = "✔",
                            fontSize = 26.sp
                        )
                    }


                    //RECHAZAR
                    Button(
                        onClick = {

			    //Descartamos la letra detectada sin agregarla y reseteamos puntuacion
                            letraPredicha = null
                            puntuacion = 0f
                            
                            esperandoRetiro = true
                            reinicio++
                        },

                        enabled = letraPredicha != null,

                        modifier = Modifier.weight(1f),

                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFFD32F2F)
                        )
                    ) {

                        Text(
                            text = "✕",
                            fontSize = 26.sp
                        )
                    }
                }

                Spacer(
                    modifier = Modifier.height(12.dp)
                )


                //FINALIZAR
                //El boton solo se habilita cuando hay al menos una letra confirmada y no hay una letra pendiente de validacion
                Button(
                    onClick = {
                        finalizado = true
                    },

                    enabled = letrasConfirmadas.isNotEmpty()
                            && letraPredicha == null,

                    modifier = Modifier.fillMaxWidth(),

                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF1976D2)
                    )
                ) {

                    Text(
                        text = "Finish",
                        fontSize = 20.sp
                    )
                }

            } else {

                //NUEVA PALABRA
                Button(
                    onClick = {
			//Cuando finalizado==true limpiamos todas las letras confirmadas
                        letrasConfirmadas.clear()

			//Reiniciamos estados
                        letraPredicha = null
                        puntuacion = 0f
                        finalizado = false
			
			//Incrementamos el reinicio para empezar de cero
                        esperandoRetiro = true
                        reinicio++
                    },

                    modifier = Modifier.fillMaxWidth(),

                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF673AB7)
                    )
                ) {

                    Text(
                        text = "Nueva palabra",
                        fontSize = 20.sp
                    )
                }
            }
        }
    }
}
