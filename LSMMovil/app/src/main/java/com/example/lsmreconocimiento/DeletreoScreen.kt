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
fun DeletreoScreen(
    onRegresar: () -> Unit
) {
    // VARIABLES DE ESTADO
    var letraPredicha by remember {
        mutableStateOf<String?>(null)
    }

    var puntuacion by remember {
        mutableFloatStateOf(0f)
    }

    val letrasConfirmadas = remember {
        mutableStateListOf<String>()
    }

    var finalizado by remember {
        mutableStateOf(false)
    }

    var reinicio by remember { mutableIntStateOf(0) }
    var esperandoRetiro by remember { mutableStateOf(false) }
    val puedeReconocer = !finalizado && letraPredicha == null

    val palabra = letrasConfirmadas.joinToString("")

    // Modalidad de reconocimiento.
    var modoFluido by remember {
        mutableStateOf(false)
    }
    // INTERFAZ PRINCIPAL
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF101820))
    ) {

        // Cámara y landmarks compartidos con Práctica.
        CameraScreen(
            onRegresar = onRegresar,
            modoDeletreo = true,
            habilitado = !finalizado,
            reinicio = reinicio,

            // Enviar modalidad seleccionada.
            modoFluido = modoFluido,

            onPrediccion = { letra, score ->
                if (!finalizado && letraPredicha == null) {
                    letraPredicha = letra
                    puntuacion = score
                    esperandoRetiro = false
                }
            }
        )

        // BOTÓN REGRESAR
        Button(
            onClick = onRegresar,

            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(16.dp)
        ) {

            Text("← Regresar")
        }
        // =====================================
// SELECTOR DE MODALIDAD
// =====================================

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
        // PANEL SUPERIOR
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
                    finalizado -> palabra
                    letraPredicha != null -> letraPredicha!!
                    else -> "-"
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
                        "Puntuación: %.3f".format(puntuacion)
                    } else {
                        "Esperando predicción..."
                    },

                    color = Color.White,
                    fontSize = 16.sp
                )
            }
        }

        // PANEL INFERIOR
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
                text = "Palabra: $palabra",
                color = Color.White,
                fontSize = 22.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(
                modifier = Modifier.height(16.dp)
            )

            if (!finalizado) {

                Text(
                    text = when {

                        letraPredicha != null ->
                            "¿Es correcta la letra?"

                        esperandoRetiro && !modoFluido ->
                            "Retira la mano y realiza la siguiente seña"

                        esperandoRetiro && modoFluido ->
                            "Realiza la siguiente seña"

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

                    // CONFIRMAR LETRA
                    Button(
                        onClick = {

                            letraPredicha?.let { letra ->

                                letrasConfirmadas.add(letra)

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


                    // RECHAZAR LETRA
                    Button(
                        onClick = {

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


                // FINALIZAR DELETREO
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

                // NUEVA PALABRA
                Button(
                    onClick = {

                        letrasConfirmadas.clear()

                        letraPredicha = null

                        puntuacion = 0f

                        finalizado = false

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