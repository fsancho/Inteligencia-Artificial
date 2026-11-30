; La anomalía de Sussman (1975): c está sobre a; hay que construir la torre a-b-c.
; Conseguir los dos subobjetivos por separado, uno detrás de otro, no funciona.
(define (problem sussman)
  (:domain blocksworld)
  (:objects a b c - block)
  (:init (on c a) (ontable a) (ontable b) (clear c) (clear b) (handempty))
  (:goal (and (on a b) (on b c))))
