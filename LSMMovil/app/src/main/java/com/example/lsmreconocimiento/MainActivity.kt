/*Punto de inicio de la aplicacion Android, se encarga de inicializar la interfaz de JetpackCompose, 
verificar/solicitar el permiso de la camara y controlar la navegacion entre el menu principal, el 
modo práctica y el modo deletreo.*/

package com.example.lsmreconocimiento

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat

//Hereda lo de ComponentActivity
class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

	//Llamada a setContent para montar el arbol de componentes de Compose de la app
        setContent {
            LSMApp()
        }
    }
}

//Definimos los 3 estados/rutas de navegacion disponibles en la aplicacion
enum class PantallaLSM {
    MENU,
    PRACTICA,
    DELETREO
}

@Composable
//Gestion de permisos y navegacion
//Este composable centraliza la pantalla que se muestra y asegura que la camara tenga permiso antes de abrir las vistas que la usan.
fun LSMApp() {
    val context = LocalContext.current
    //La pantalla actual inicia en el menu al arrancar la app
    var pantallaActual by remember {
        mutableStateOf(PantallaLSM.MENU)
    }
    //La pantalla a la que desea ir el usuario, si aun no tiene permiso de camara
    var pantallaPendiente by remember {
        mutableStateOf(PantallaLSM.PRACTICA)
    }
    //Comprobacion de permisos concedidos
    var permisoConcedido by remember {
        mutableStateOf(
            //Revisa el estado de los permisos
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        )
    }

    //Funcion que solicita permisos al usuario 
    val solicitarPermiso =
        rememberLauncherForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { concedido ->
            //Si el usuario acepta se actualiza la variable permisoConcedido y navega automaticamente a la pantalla pendiente
            permisoConcedido = concedido
            if (concedido) {
                pantallaActual = pantallaPendiente
            }
        }
        
    //Si ya hay permisos, cambia pantallaActual de inmediato, sino guarda pantallaPendiente y lanza el dialogo del sistema para pedir el permiso de la camara
    fun abrirPantalla(pantalla: PantallaLSM) {
        if (permisoConcedido) {
            pantallaActual = pantalla
        } else {
            pantallaPendiente = pantalla

            solicitarPermiso.launch(
                Manifest.permission.CAMERA
            )
        }
    }

    //Dependiendo de cual sea nuestra pantalla actual
    when (pantallaActual) {
        PantallaLSM.MENU -> {
            //Muestra el MenuScreen y pasa los callbacks onPractica y onDeletreo
            MenuScreen(
                onPractica = {
                    abrirPantalla(PantallaLSM.PRACTICA)
                },
                onDeletreo = {
                    abrirPantalla(PantallaLSM.DELETREO)
                }
            )
        }

        PantallaLSM.PRACTICA -> {
            //Renderiza CameraScreen
            CameraScreen(
                onRegresar = {
                    pantallaActual = PantallaLSM.MENU
                }
            )
        }

        PantallaLSM.DELETREO -> {
        //Renderiza DeletreoScreen
            DeletreoScreen(
                onRegresar = {
                    pantallaActual = PantallaLSM.MENU
                }
            )
        }
    }
}

@Composable
//Pantalla Inicial
fun MenuScreen(
    onPractica: () -> Unit,
    onDeletreo: () -> Unit
) {

    //Vista centrada sobre fondo oscuro
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF101820))
            .padding(24.dp),

        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {

        Text(
            text = "Reconocimiento LSM", //Titulo
            fontSize = 30.sp,
            fontWeight = FontWeight.Bold,
            color = Color.White
        )

        Spacer(
            modifier = Modifier.height(16.dp)
        )

        Text(
            text = "Lengua de Señas Mexicana", //Subtitulo
            fontSize = 18.sp,
            color = Color.LightGray
        )

        Spacer(
            modifier = Modifier.height(60.dp)
        )
        
	//Botones de ancho completo
	//Práctica para ir a CamaraScreen en modo práctica
        Button(
            onClick = onPractica,

            modifier = Modifier
                .fillMaxWidth()
                .height(65.dp),

            shape = RoundedCornerShape(16.dp),

            colors = ButtonDefaults.buttonColors(
                containerColor = Color(0xFF673AB7)
            )
        ) {

            Text(
                text = "Práctica",
                fontSize = 22.sp
            )
        }

        Spacer(
            modifier = Modifier.height(24.dp)
        )

	//Deletreo dispara onDeletreo para ir a DeletreoScreen
        Button(
            onClick = onDeletreo,

            modifier = Modifier
                .fillMaxWidth()
                .height(65.dp),

            shape = RoundedCornerShape(16.dp),

            colors = ButtonDefaults.buttonColors(
                containerColor = Color(0xFF1976D2)
            )
        ) {

            Text(
                text = "Deletreo",
                fontSize = 22.sp
            )
        }
    }
}

