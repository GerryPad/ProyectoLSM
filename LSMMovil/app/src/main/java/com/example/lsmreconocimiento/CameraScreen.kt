package com.example.lsmreconocimiento

import android.Manifest //consulta el permiso de acceso a la camara
import android.content.pm.PackageManager
import android.graphics.Bitmap //representa las imagenes capturada por la camara
import android.graphics.Matrix //para rotacion y efecto espejo en la imagen
import android.util.Log
//Para configurar, vizualizar y analizar imagenes mediantee CamaraX
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
//elementos necesarios para contruir la interfaz
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.background
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.material3.Button
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.Alignment
import androidx.compose.ui.unit.dp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
//comprobacion de permisos
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner

import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@Composable
fun CameraScreen(
    onRegresar: () -> Unit, //al presionar Regresar ejecuta esta funcion
    modoDeletreo: Boolean = false, //modo practica o modo Deletreo
    habilitado: Boolean = true, //indica si el proceso del reconocimiento en Deletreo esta habilitado
    reinicio: Int = 0, //inidica un nuevo reconocimiento
    modoFluido: Boolean = false, //modo normal o modo fluido
    onPrediccion: (String, Float) -> Unit = { _, _ -> } //comunica la letra reconocida y la confianza
) {
    val callbackActual by rememberUpdatedState(onPrediccion) //actializa la funcion que comunica las predicciones
    val bloqueado = remember { AtomicBoolean(false) }//bloquea hasta la confirmacion de la letra
    val versionReinicio = remember { AtomicInteger(0) }//contador que indica cuando iniciar otro reconocimiento
    val habilitadoActual = remember { AtomicBoolean(true) }

    // Modalidad seleccionada por usuario
    val modoFluidoActual = remember { AtomicBoolean(modoFluido) }

    //actualiza variables compartidas
    SideEffect {
        versionReinicio.set(reinicio)
        habilitadoActual.set(habilitado)
        modoFluidoActual.set(modoFluido)
    }

    val context = LocalContext.current //acceso a recuersos de Android
    val lifecycleOwner = LocalLifecycleOwner.current

    var letra by remember {//almacena la letra reconocida
        mutableStateOf("Esperando mano...")
    }

    var puntuacion by remember {//confianza de la prediccion
        mutableFloatStateOf(0f)
    }

    var estado by remember {
        mutableStateOf("ESPERANDO")
    }

    var landmarksActuales by remember {//para los puntos de referencia de la mano
        mutableStateOf<
                List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>
                >(emptyList())
    }

    var anchoImagen by remember {
        mutableIntStateOf(0)
    }
    var altoImagen by remember {
        mutableIntStateOf(0)
    }
    //mostrar en la pantalla las imagenes de la camara
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER //en toda la pantalla
        }
    }

    val permisoConcedido = ContextCompat.checkSelfPermission(
            context, Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

    if (!permisoConcedido) {
        Text("Se necesita permiso de cámara")
        return
    }

    DisposableEffect(lifecycleOwner) {
        val executor = Executors.newSingleThreadExecutor()
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        var cameraProvider: ProcessCameraProvider? = null
        var activo = true
        var recursos: Triple<
                HandLandmarkerHelper,
                LSMClassifier,
                DynamicLSMClassifier
                >? = null

        val listener = Runnable {
            if (!activo) return@Runnable
            try {
                val provider = cameraProviderFuture.get()
                cameraProvider = provider

                val preview = Preview.Builder()
                    .build()
                    .also {
                        it.surfaceProvider =
                            previewView.surfaceProvider
                    }
                //configuracion del analizador
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(
                        ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST //coserva el fotograma reciente
                    )
                    .setOutputImageFormat(
                        ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888 //formato de imagen 4bytes
                    )
                    .build()
                //executor procesa las imagenes en un hilo secundario
                executor.execute {
                    try {
                        // Inicializar MediaPipe
                        val detectorActivo = HandLandmarkerHelper(context)

                        // Inicializar TensorFlow Lite, modelo de estatico
                        val clasificadorActivo = try {
                            LSMClassifier(context)
                        } catch (e: Exception) {
                            detectorActivo.close()
                            throw e
                        }
                        // Inicializar el modelo dinámico
                        val clasificadorDinamico = try {
                            DynamicLSMClassifier(context)
                        } catch (e: Exception) {
                            clasificadorActivo.close()
                            detectorActivo.close()
                            throw e
                        }

                        // Crear la máquina de estados
                        val reconocedorDinamico = DynamicRecognizer(
                            clasificadorDinamico
                        )

                        // Guardar referencias para liberar los recursos
                        recursos = Triple(
                            detectorActivo,
                            clasificadorActivo,
                            clasificadorDinamico
                        )

                        // Estado local del analizador, utilizado solo en modo Deletreo
                        var reinicioVisto = versionReinicio.get()
                        var esperandoRetiro = false
                        var framesSinMano = 0
                        var letraEstable = ""
                        var framesEstables = 0
                        var inicioEstabilidad = 0L
                        //reinicia la maquina de estados
                        fun limpiarIntento() {
                            reconocedorDinamico.reiniciar()
                            letraEstable = ""
                            framesEstables = 0
                            inicioEstabilidad = 0L
                        }
                        //comunica la prediccion valida
                        fun publicar(letraNueva: String, score: Float) {
                            if (!habilitadoActual.get()) return
                            if (!bloqueado.compareAndSet(false, true)) return
                            ContextCompat.getMainExecutor(context).execute {
                                if (activo && habilitadoActual.get()) {
                                    callbackActual(letraNueva, score)
                                }
                            }
                        }

                        //configurar analisis de imágenes
                        analysis.setAnalyzer(executor) { imageProxy ->

                            try {
                                //convierte imagen
                                val bitmap = convertirImagen(imageProxy)

                                // detecta mano
                                val resultado = detectorActivo.detectar(bitmap)

                                if (modoDeletreo) {
                                    val hayMano = resultado.landmarks().isNotEmpty()
                                    val version = versionReinicio.get()
                                    if (version != reinicioVisto) {
                                        reinicioVisto = version
                                        esperandoRetiro = true
                                        framesSinMano = 0
                                        bloqueado.set(true)
                                        limpiarIntento()
                                    }
                                    //actualiza los puntos de landmarks
                                    val puntos = if (hayMano) resultado.landmarks()[0].toList()
                                    else emptyList()
                                    ContextCompat.getMainExecutor(context).execute {
                                        if (activo) {
                                            landmarksActuales = puntos
                                            anchoImagen = bitmap.width
                                            altoImagen = bitmap.height
                                        }
                                    }

                                    if (!habilitadoActual.get()) {
                                        bloqueado.set(true)
                                        limpiarIntento()
                                    } else if (esperandoRetiro) {
                                    //modalidad normal y fluida
                                        if (!hayMano) {
                                            framesSinMano++
                                        } else {
                                            framesSinMano = 0
                                        }

                                        //seleccionar los frames según la modalidad
                                        val framesRequeridos = if (modoFluidoActual.get()) {
                                            0
                                        } else {
                                            5
                                        }

                                        if (framesSinMano >= framesRequeridos) {
                                            esperandoRetiro = false
                                            bloqueado.set(false)
                                            limpiarIntento()
                                        }

                                    } else if (!bloqueado.get()) {
                                        val mano = resultado.landmarks().firstOrNull()
                                        val izquierda = resultado.handednesses()
                                            .firstOrNull()?.firstOrNull()?.categoryName() == "Left"
                                        val dinamico = reconocedorDinamico.procesar(mano, izquierda)

                                        if (dinamico.prediccion != null) {//analiza el movimiento
                                            publicar(dinamico.prediccion.letra,
                                                dinamico.prediccion.puntuacion)
                                            letraEstable = ""
                                            framesEstables = 0
                                        } else if (mano != null &&
                                            dinamico.estado == DynamicRecognizer.Estado.ESPERANDO) {
                                            val caracteristicas = LandmarkProcessor.procesarEstatico( //se ejecuta el reconocimiento estatico
                                                mano, izquierda)
                                            if (caracteristicas != null) {
                                                val pred = clasificadorActivo.predecir(caracteristicas)
                                                val ahora = System.nanoTime() / 1_000_000L
                                                if (pred.letra != letraEstable) { //despues de la prediccion, se comprueba confianza
                                                    letraEstable = pred.letra
                                                    framesEstables = 1
                                                    inicioEstabilidad = ahora
                                                } else {
                                                    framesEstables++
                                                }
                                                // Estabilidad temporal
                                                if (framesEstables >= 12 &&
                                                    ahora - inicioEstabilidad >= 650L) {
                                                    publicar(pred.letra, pred.puntuacion)
                                                }
                                            }
                                        } else {
                                            letraEstable = ""
                                            framesEstables = 0
                                        }
                                    }
                                } else {
                                    if (resultado.landmarks().isNotEmpty()) {
                                        val mano = resultado.landmarks()[0]
                                        val tipoMano = resultado.handednesses()
                                            .firstOrNull()
                                            ?.firstOrNull()
                                            ?.categoryName()

                                        val manoIzquierda = tipoMano == "Left"

                                        //Acualizar landmarks actuales
                                        val puntosDetectados = mano.toList()

                                        val anchoDetectado = bitmap.width
                                        val altoDetectado = bitmap.height

                                        ContextCompat.getMainExecutor(context).execute {
                                            if (activo) {
                                                landmarksActuales = puntosDetectados

                                                anchoImagen = anchoDetectado
                                                altoImagen = altoDetectado
                                            }
                                        }
                                        //analiza movimiento
                                        val resultadoDinamico =
                                            reconocedorDinamico.procesar(
                                                landmarks = mano,
                                                manoIzquierda = manoIzquierda
                                            )

                                        // Decide el tipo de reconocimiento
                                        when (resultadoDinamico.estado) {

                                            DynamicRecognizer.Estado.ESPERANDO -> {

                                                // Reconocimiento estatico
                                                val caracteristicas =
                                                    LandmarkProcessor.procesarEstatico(
                                                        mano,
                                                        manoIzquierda
                                                    )

                                                if (caracteristicas != null) {
                                                    val prediccion =
                                                        clasificadorActivo.predecir(
                                                            caracteristicas
                                                        )

                                                    ContextCompat.getMainExecutor(context)
                                                        .execute {
                                                            if (activo) {
                                                                letra = prediccion.letra
                                                                puntuacion =
                                                                    prediccion.puntuacion
                                                                estado = "DETECTADO"
                                                            }
                                                        }
                                                }
                                            }

                                            DynamicRecognizer.Estado.CAPTURANDO -> {
                                                // Se está realizando una seña dinamica
                                                // No ejecutamos el modelo estático
                                                ContextCompat.getMainExecutor(context)
                                                    .execute {
                                                        if (activo) {
                                                            estado = "CAPTURANDO"
                                                            letra = "..."
                                                            puntuacion = 0f
                                                        }
                                                    }
                                            }

                                            DynamicRecognizer.Estado.PAUSA -> {
                                                // La captura termino
                                                // Mostrar resultado si existe una prediccion
                                                val prediccion =
                                                    resultadoDinamico.prediccion
                                                if (prediccion != null) {
                                                    ContextCompat.getMainExecutor(context)
                                                        .execute {
                                                            if (activo) {
                                                                letra = prediccion.letra
                                                                puntuacion =
                                                                    prediccion.puntuacion
                                                                estado = "DETECTADO"
                                                            }
                                                        }
                                                }
                                            }
                                        }

                                    } else {
                                        // mano no detectada
                                        val resultadoDinamico =
                                            reconocedorDinamico.procesar(
                                                landmarks = null,
                                                manoIzquierda = false
                                            )

                                        ContextCompat.getMainExecutor(context)
                                            .execute {
                                                if (activo) {
                                                    landmarksActuales = emptyList()
                                                    if (resultadoDinamico.prediccion != null) {
                                                        // Se completo una seña al retirar la mano
                                                        letra =
                                                            resultadoDinamico.prediccion.letra
                                                        puntuacion =
                                                            resultadoDinamico.prediccion.puntuacion
                                                        estado = "DETECTADO"
                                                    } else {
                                                        letra = "Mano no detectada"
                                                        puntuacion = 0f
                                                        estado = "SIN_MANO"
                                                    }
                                                }
                                            }
                                    }
                                } // Fin del modo Practica

                            } catch (e: Exception) {
                                Log.e(
                                    "LSM",
                                    "Error durante el reconocimiento",
                                    e
                                )
                            } finally {

                                imageProxy.close()
                            }
                        }

                    } catch (e: Exception) {
                        Log.e(
                            "LSM",
                            "Error al inicializar los modelos",
                            e
                        )

                        ContextCompat.getMainExecutor(context)
                            .execute {
                                if (activo) {
                                    letra = "Error al cargar modelo"
                                    puntuacion = 0f
                                    estado = "ERROR"
                                }
                            }
                    }
                }
                provider.unbindAll()

                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )

            } catch (e: Exception) {
                Log.e("LSM", "Error iniciando cámara", e)
            }
        }

        cameraProviderFuture.addListener(
            listener,
            ContextCompat.getMainExecutor(context)
        )

        onDispose {
            activo = false
            //Detener el analisis de imagenes
            cameraProvider?.unbindAll()

            //Liberar modelos despues de las tareas pendientes
            executor.execute {

                recursos?.first?.close()
                recursos?.second?.close()
                recursos?.third?.close()
                recursos = null
            }

            //Finalizar el executor cuando termine sus tareas
            executor.shutdown()
        }
    }

    Box(
        modifier = Modifier.fillMaxSize()
    ) {
        // VISTA DE LA CAMARA
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )

        // VISUALIZACION DE LANDMARKS
        HandLandmarksOverlay(
            landmarks = landmarksActuales,
            imageWidth = anchoImagen,
            imageHeight = altoImagen,
            modifier = Modifier.fillMaxSize()
        )

        if (!modoDeletreo) {
            // COLORES SEGUN EL ESTADO
            val colorEstado = when (estado) {
                "DETECTADO" -> Color(0xFF4CAF50)
                "CAPTURANDO" -> Color(0xFF03A9F4)
                "SIN_MANO" -> Color(0xFFFF9800)
                "ERROR" -> Color(0xFFF44336)
                else -> Color(0xFFFFEB3B)
            }

            val mensajeEstado = when (estado) {
                "DETECTADO" -> "Mano detectada"
                "CAPTURANDO" -> "Capturando seña dinámica..."
                "SIN_MANO" -> "Mano no detectada"
                "ERROR" -> "Error de reconocimiento"
                else -> "Esperando detección..."
            }

            // PANEL DE PREDICCION
            Column(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .padding(
                        start = 16.dp,
                        end = 16.dp,
                        top = 95.dp,
                        bottom = 16.dp
                    )
                    .background(
                        color = Color(0xFF17212B).copy(alpha = 0.88f),
                        shape = RoundedCornerShape(20.dp)
                    )
                    .padding(20.dp),

                horizontalAlignment = Alignment.CenterHorizontally
            ) {

                Text(
                    text = "Reconocimiento LSM",
                    fontSize = 24.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color.White
                )

                Spacer(
                    modifier = Modifier.height(12.dp)
                )

                // Estado actual
                Text(
                    text = mensajeEstado,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Medium,
                    color = colorEstado
                )

                Spacer(
                    modifier = Modifier.height(16.dp)
                )

                // Letra reconocida
                Text(
                    text = if (estado == "DETECTADO") {
                        letra
                    } else {
                        "-"
                    },
                    fontSize = 64.sp,
                    fontWeight = FontWeight.Bold,
                    color = colorEstado
                )

                Spacer(
                    modifier = Modifier.height(8.dp)
                )

                // Puntuación del modelo
                Text(
                    text = if (estado == "DETECTADO") {
                        "Puntuación: %.3f".format(puntuacion)
                    } else {
                        "Puntuación: --"
                    },
                    fontSize = 16.sp,
                    color = Color.White
                )
            }

            // BOTON PARA REGRESAR AL MENU
            Button(
                onClick = onRegresar,

                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(
                        start = 16.dp,
                        top = 16.dp
                    )
            ) {

                Text("← Regresar")
            }
        } // Panel y regreso exclusivos de Practica

    }
}

private fun convertirImagen(
    imageProxy: androidx.camera.core.ImageProxy
): Bitmap {

    val plane = imageProxy.planes[0]
    val buffer = plane.buffer

    buffer.rewind()

    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride

    require(pixelStride == 4) {
        "Formato RGBA inesperado"
    }

    val ancho = imageProxy.width
    val alto = imageProxy.height

    // El stride puede incluir bytes de relleno
    val anchoBuffer = rowStride / pixelStride

    val bitmapCompleto = Bitmap.createBitmap(
        anchoBuffer,
        alto,
        Bitmap.Config.ARGB_8888
    )

    bitmapCompleto.copyPixelsFromBuffer(buffer)

    val bitmap = Bitmap.createBitmap(
        bitmapCompleto,
        0,
        0,
        ancho,
        alto
    )

    val matriz = Matrix().apply {
        postRotate(
            imageProxy.imageInfo.rotationDegrees.toFloat()
        )

        // Reproducir el efecto espejo
        postScale(-1f, 1f)
    }

    return Bitmap.createBitmap(
        bitmap,
        0,
        0,
        bitmap.width,
        bitmap.height,
        matriz,
        true
    )
}