window.addEventListener("scroll",function(){
    var header2 = document.querySelector("header2");
    header2.classList.toggle("abajo",window.scrollY>0);
})

function mostrarOcultarCampoSecundario() {
    var campoSuperior = document.getElementById('clus');
    var campoSecundario1 = document.getElementById('ctitulo');
    var campoSecundario2 = document.getElementById('titulo');

    if (campoSuperior.value === '1') {
      campoSecundario1.style.display = 'block';  // Mostrar campo secundario
      campoSecundario2.style.display = 'block';  // Mostrar campo secundario
    } else {
      campoSecundario1.style.display = 'none';   // Ocultar campo secundario
      campoSecundario2.style.display = 'none';   // Ocultar campo secundario
    }
}

function habilitarBotonEnvio() {
    var opcionesSeleccionadas = document.querySelectorAll('select[name="sel[]"] option:checked');
    var botonEnvio = document.getElementById('Enviar');

    if (opcionesSeleccionadas.length >= 2) {
      botonEnvio.disabled = false;  // Habilitar botón de envío
    } else {
      botonEnvio.disabled = true;   // Deshabilitar botón de envío
    }
}

window.addEventListener("DOMContentLoaded", function() {
  var tabla = document.getElementById("tabla");
  var filas = tabla.getElementsByTagName("tr");
  var numero = 0;

  for (var i = 0; i < filas.length; i++) {
    if(i>=2){
        filas[i].setAttribute("id", numero);
        if(i!=2){
          filas[i].style.display = "none"
        }
        numero=numero+1;
    }
  }
});

function mostrarFilaSeleccionada() {
  // Obtener el valor seleccionado en el formulario
  var indiceSeleccionado = document.getElementById("regla").value;
  var tabla = document.getElementById('tabla')
  
  // Mostrar solo la fila seleccionada y ocultar las demás filas
  var filas = tabla.getElementsByTagName("tr");
  for (var i = 0; i < filas.length; i++) {
    if(filas[i].id === indiceSeleccionado){
      filas[i].style.display = "table-row";
    }else if(filas[i].id!=""){
      filas[i].style.display = "none";
    }
  }
}

function closeToast(){
  let toast = document.getElementById("toast");
  toast.style.transform = "translate(400px)";
}

function openToast(){
  let toast = document.getElementById("toast");
  toast.style.transform = "translate(0px)";
}

function guardarPosicionScroll() {
  var posicionScroll = window.pageYOffset || document.documentElement.scrollTop || document.body.scrollTop;
  localStorage.setItem('scrollPosition', posicionScroll);
}

function restaurarPosicionScroll() {
  var posicionScroll = localStorage.getItem('scrollPosition');
  if (posicionScroll) {
    window.scrollTo(0, posicionScroll);
    localStorage.removeItem('scrollPosition');
  }
}

window.addEventListener('load', restaurarPosicionScroll);
window.addEventListener('load', openToast);

function mostrarOcultar() {
  var campoSuperior = document.getElementById('algoritmo');
  var campoSecundario1 = document.getElementById('carbol');
  var campoSecundario2 = document.getElementById('cbosque');
  var campoSecundario3 = document.getElementById('cb1');
  var campoSecundario4 = document.getElementById('b1');

  if (campoSuperior.value === '1') {
    campoSecundario1.style.display = '';  // Mostrar campo secundario
    campoSecundario2.style.display = 'none';  // Ocultar campo secundario
    campoSecundario3.style.display = 'none';  // Ocultar campo secundario
    campoSecundario4.style.display = 'none';  // Ocultar campo secundario
  } else {
    campoSecundario1.style.display = 'none';  // Ocultar campo secundario
    campoSecundario2.style.display = '';  // Mostrar campo secundario
    campoSecundario3.style.display = '';  // Mostrar campo secundario
    campoSecundario4.style.display = '';  // Mostrar campo secundario
  }
}